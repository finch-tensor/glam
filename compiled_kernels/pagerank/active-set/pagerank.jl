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

# Out-degrees the GLAM backend computes outside of Finch kernels.

# The number of entries row i of the matrix A stores, for each row i, as a
# Dense Float64 vector with fill 0.0. A is Dense over its rows (Python axis
# 0), and its rows are the inner level. A sparse row level reads only its ptr
# vector, so this never walks the edges. It counts the stored entries, so it
# equals the sum of A over each row only when A stores no explicit fills.
function glam_outdegree(A)
    rows = A.lvl
    n = rows.shape
    deg = Vector{Float64}(undef, n)
    glam_row_lengths!(deg, rows.lvl)
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, deg), n))
end

glam_row_lengths!(deg, lvl::Finch.DenseLevel) = fill!(deg, lvl.shape)

function glam_row_lengths!(
    deg, lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel},
)
    ptr = lvl.ptr
    @inbounds for i in eachindex(deg)
        deg[i] = ptr[i + 1] - ptr[i]
    end
    return deg
end

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#19658 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#19658, G, damping, max_iter, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_2ed3807c6fee4f9eb20a49107573fea4(v0,v1,v2,v3,v4)
        v4[] := finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 1
# arguments: degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #degree#19655 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#19656 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19664 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#19664, #degree#19655, #rank#19656, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_2b2b74bb0af1479eaf5f84acd84c1624(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16,v17)
        for v18 = 1:v12
            v6[v18] := (max(v0[v18],1) / v1[])
        end
        v0 .= 0.0
        for v19 = 1:v16
            v0[v19] <<Finch.initwrite(0.0)>>= v6[v19]
        end
        v7[] := ((1.0 - v1[]) / finch_size(v2,0))
        for v20 = 1:v15
            v3[v20] := 1.0
        end
        for v21 = 1:v15
            v8[v21] := (v3[v21] / finch_size(v2,0))
        end
        v3 .= 0.0
        for v22 = 1:v17
            v3[v22] <<Finch.initwrite(0.0)>>= v8[v22]
        end
        v9[] := 1.0
        v10[] := 0
        v11[] := Finch.and((v10[] < v4[]),(v9[] > v5[]))
        return v11,v6,v8,v2,v0,v10,v4,v3,v7,v5
    end
end)

# block kernel 2
# arguments: #rank#19656 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#19655 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#19673 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#19673, #rank#19656, #weight_prev#19665, G, degree, iter, max_iter, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_adadcafbe374486db4691258e446205a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        for v18 = 1:v11
            v8[v18] := (v0[v18] / v1[v18])
        end
        v9 .= 0.0
        for v19 = 1:v16
            v9[v19] <<Finch.initwrite(0.0)>>= v8[v19]
        end
        v10[] := finch_size(v8,0)
        return v10,v0,v9,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#19656 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#19657 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#19664 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#19672 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#19666, #condition#19664, #init_arg#19672, #new_rank#19657, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance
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
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = 1
        v17 = 1
        v19 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_a4fa2933c29d43d9b4fdfa897d4cfa7f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v23,v24)
        v10 .= 0.0
        for v26 = 1:v16
            if !isequal(v1[v26],0.0)
                for v27 = 1:v17
                    v10[v27] += (v0[v27,v26] * v1[v26])
                end
            end
        end
        for v28 = 1:v23
            v11[v28] := (v10[v28] + v2[])
        end
        v12 .= 0.0
        for v29 = 1:v19
            v12[] += abs((v3[v29] - v11[v29]))
        end
        v13 .= 0.0
        for v30 = 1:v24
            v13[v30] <<Finch.initwrite(0.0)>>= v11[v30]
        end
        v4[] += 1
        v14[] := Finch.and((v4[] < v5[]),(v12[] > v6[]))
        v15[] := finch_size(v11,0)
        return v7,v14,v15,v11,v10,v8,v0,v9,v4,v5,v13,v2,v6
    end
end)

# block kernel 4
# arguments: #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#19664 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#19657 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#19675 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#19666, #active_result#19671, #condition#19664, #init_arg#19675, #new_rank#19657, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_5569fc07d78a47ae9a0de12e518df11d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := finch_size(v0,0)
        return v1,v0,v2,v13,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 5
# arguments: #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#19664 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#19657 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#19671_in_dense#19676 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#19684 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#19671_alt#19674, ##active_result#19671_in_dense#19676, #active#19666, #active_result#19671, #condition#19664, #init_arg#19684, #new_rank#19657, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_1daf22da2d8b4a3f8c85c6de79188c34(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := true
        v15[] := finch_size(v0,0)
        return v1,v14,v0,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 6
# arguments: ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#19671_in_dense#19676 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#19664 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#19657 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_in_dense#19676, #active#19666, #active_result#19671, #condition#19664, #new_rank#19657, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
    Finch.@finch_kernel function kernel_2666b99ed978457f8dfdbf1d2930b581(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v16,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 7
# arguments: #new_rank#19657 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#19666_est#19687 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19666_use_dense#19686 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_alt#19683, ##active#19666_use_dense#19686, ##active_result#19671_alt#19674, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
    Finch.@finch_kernel function kernel_5da302261179436b941d415ba5c81546(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v29 = 1:v17
            v14[v29] := (v0[v29] / v1[v29])
        end
        v15[] := min(finch_size(v2,0),finch_size(v3,0))
        v16[] := (v15[] > (0.1 * finch_size(v3,0)))
        return v2,v16,v4,v3,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 8
# arguments: #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_use_dense#19686 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#19666_alt#19683, ##active#19666_use_dense#19686, ##active_result#19671_alt#19674, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_93f70e202c6349ed8307d5f03636210e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v26 = 1:v15
            v14[v26] := (abs((v0[v26] - v1[v26])) > (0.0001 * abs(v0[v26])))
        end
        return v2,v3,v4,v14,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

# block kernel 9
# arguments: #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#19666_alt#19683, ##active_result#19671_alt#19674, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_1fd1ee83fbb64b16b6c45eeb270f0b60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v25 = 1:v14
            if !isequal((abs((v0[v25] - v1[v25])) > (0.0001 * abs(v0[v25]))),false)
                v13[v25] <<Finch.initwrite(false)>>= (abs((v0[v25] - v1[v25])) > (0.0001 * abs(v0[v25])))
            end
        end
        return v13,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v1
    end
end)

# block kernel 10
# arguments: ##active#19666_stored#19688 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#19666_use_dense#19686 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_alt#19683, ##active#19666_use_dense#19686, ##active_result#19671_alt#19674, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_acd32f1bea384edbadbe9e3ae9fa0ae3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 11
# arguments: ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_use_dense#19686 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#19666_alt#19683, ##active#19666_use_dense#19686, ##active_result#19671_alt#19674, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_0e418dce74054a2a9e08031360ffa5a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            v14[v26] <<Finch.initwrite(false)>>= v0[v26]
        end
        return v0,v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 12
# arguments: ##active#19666_use_dense#19686 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active#19666_use_dense#19686, ##active_result#19671_alt#19674, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e04ec84447364a759ce61443e2b6766a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 13
# arguments: #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = 1
    Finch.@finch_kernel function kernel_d33d85b4864744fda7f769663bf46939(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v26 = 1:v15
            if v0[v26]
                v2[v26] := v1[v26]
            end
        end
        return v3,v4,v5,v0,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

# block kernel 14
# arguments: ##active#19666_stored#19678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#19679 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#19671_est#19680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#19671_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_use_dense#19677, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ca1ac611676e4d819332032a84207e03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v18[] := (v17[] > (0.1 * finch_size(v3,0)))
        return v4,v5,v6,v18,v7,v3,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 15
# arguments: #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#19671_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_use_dense#19677, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_8ab1069fb7ac47e39827565cae152534(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= false
        for v27 = 1:v16
            if !isequal(v0[v27],false)
                for v28 = 1:v18
                    v15[v28] |= Finch.and(v0[v27],v1[v28,v27])
                end
            end
        end
        return v2,v3,v4,v5,v0,v15,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 16
# arguments: #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_192ccd3d9c81444aaa96b91ec41b8234(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= false
        for v26 = 1:v15
            if !isequal(v0[v26],false)
                for v27 = 1:v17
                    if !isequal(Finch.and(v0[v26],v1[v27,v26]),false)
                        v14[v27] |= Finch.and(v0[v26],v1[v27,v26])
                    end
                end
            end
        end
        return v2,v3,v14,v0,v4,v5,v6,v1,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 17
# arguments: ##active_result#19671_stored#19681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#19671_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_use_dense#19677, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c6883371db8b4d8f955ed5c308342884(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v16,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 18
# arguments: ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_use_dense#19677, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_80baba0ef06744b0be2b0270979fa67a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v27 = 1:v16
            v15[v27] <<Finch.initwrite(false)>>= v0[v27]
        end
        return v1,v2,v0,v3,v4,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 19
# arguments: ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v15 = 1
    Finch.@finch_kernel function kernel_64d735e7297541ab8a5267376d2f5139(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v26 = 1:v15
            if v0[v26]
                v2[v26] := v1[v26]
            end
        end
        return v0,v3,v4,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

# block kernel 20
# arguments: ##active#19666_stored#19678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#19679 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#19671_est#19680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#19671_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_use_dense#19677, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_ca1ac611676e4d819332032a84207e03

# block kernel 21
# arguments: ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#19671_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_use_dense#19677, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_3cc302d7594e485aaf4733a0ce11240b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= false
        for v27 = 1:v16
            if !isequal(v0[v27],false)
                for v28 = 1:v18
                    v15[v28] |= Finch.and(v0[v27],v1[v28,v27])
                end
            end
        end
        return v0,v2,v3,v4,v5,v15,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 22
# arguments: ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_873988fe991947e99390fbb935988198(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= false
        for v26 = 1:v15
            if !isequal(v0[v26],false)
                for v27 = 1:v17
                    if !isequal(Finch.and(v0[v26],v1[v27,v26]),false)
                        v14[v27] |= Finch.and(v0[v26],v1[v27,v26])
                    end
                end
            end
        end
        return v0,v2,v14,v3,v4,v5,v6,v1,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 23
# arguments: ##active_result#19671_stored#19681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#19671_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_use_dense#19677, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_c6883371db8b4d8f955ed5c308342884

# block kernel 24
# arguments: ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_use_dense#19677, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_80baba0ef06744b0be2b0270979fa67a

# block kernel 25
# arguments: ##active_result#19671_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#19671_in_dense#19676 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_in_dense#19676, ##active_result#19671_use_dense#19677, #active#19666, #active_result#19671, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b9c047dddb354d739862ef1f79572ba6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v16,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 26
# arguments: #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#19671_in_dense#19676 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#19668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#19669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_in_dense#19676, #active#19666, #active_result#19671, #new_rank_merged#19669, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_5ab80aaef74a4bcd970ed9ccd31ab84e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        for v31 = 1:v19
            if !isequal(v2[v31],0.0)
                for v32 = 1:v18
                    v16[v32] += (ifelse(v0[v32],1,0) * v1[v32,v31] * v2[v31])
                end
            end
        end
        for v33 = 1:v18
            v17[v33] := ifelse(v0[v33],v16[v33],v3[v33])
        end
        return v4,v5,v6,v7,v8,v0,v17,v9,v1,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 27
# arguments: ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_in_dense#19676 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#19668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#19669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_in_dense#19676, #active#19666, #active_result#19671, #new_rank_merged#19669, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_f6dde96c499b41139c3295508bee16d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        for v31 = 1:v19
            if !isequal(v2[v31],0.0)
                for v32 = 1:v18
                    v16[v32] += (ifelse(v0[Finch.follow(v32)],1,0) * v1[v32,v31] * v2[v31])
                end
            end
        end
        v17 .= 0.0
        for v33 = 1:v18
            v17[v33] <<Finch.initwrite(0.0)>>= ifelse(v0[v33],v16[v33],v3[v33])
        end
        return v4,v5,v0,v6,v7,v8,v17,v9,v1,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 28
# arguments: #new_rank_merged#19669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19666_alt#19683 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#19671_alt#19674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#19671_in_dense#19676 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#19666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#19671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#19665 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#19667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#19657 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#19664 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_alt#19683, ##active#19666_in_dense#19685, ##active_result#19671_alt#19674, ##active_result#19671_in_dense#19676, #active#19666, #active_result#19671, #condition#19664, #new_rank#19657, #new_rank_last#19667, #weight_prev#19665, G, degree, iter, max_iter, rank, teleport, tolerance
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_79462757d7f44c50a409fea789417237(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v30)
        v15 .= 0.0
        for v31 = 1:v19
            v15[v31] <<Finch.initwrite(0.0)>>= v0[v31]
        end
        for v32 = 1:v19
            v16[v32] := (v0[v32] + v1[])
        end
        v17 .= 0.0
        for v33 = 1:v20
            v17[] += abs((v2[v33] - v16[v33]))
        end
        v2 .= 0.0
        for v34 = 1:v30
            v2[v34] <<Finch.initwrite(0.0)>>= v16[v34]
        end
        v3[] += 1
        v18[] := Finch.and((v3[] < v4[]),(v17[] > v5[]))
        return v6,v7,v8,v9,v10,v11,v18,v16,v15,v12,v13,v14,v3,v4,v2,v1,v5
    end
end)

# block kernel 29
# arguments: ##active_result#19671_in_dense#19676 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#19671_in_alt#19682 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_in_dense#19685, ##active_result#19671_in_alt#19682, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6760efee376c44d9aa6a60a64f69b430(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 30
# arguments: ##active#19666_in_dense#19685 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#19666_in_alt#19689 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19666_in_alt#19689, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aaca4f1f37754e72a747258af54dfe66(v0,v1,v2)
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
glam_alloc_5(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))

function pagerank(G, damping, tolerance, max_iter)
    local _init_arg_19658, rank, degree, _degree_19655, teleport, _rank_19656, rank_diff, iter, _condition_19664, weight, _weight_prev_19665, _init_arg_19673, _active_19666, new_rank, _new_rank_19657, _init_arg_19672, _new_rank_last_19667, _active_result_19671, _init_arg_19675, __active_result_19671_alt_19674, __active_result_19671_in_dense_19676, _init_arg_19684, __active_19666_alt_19683, __active_19666_in_dense_19685, __active_19666_est_19687, __active_19666_use_dense_19686, __active_19666_stored_19688, __active_19666_stored_19678, _G_stored_19679, __active_result_19671_est_19680, __active_result_19671_use_dense_19677, __active_result_19671_stored_19681, _new_rank_new_19668, _new_rank_merged_19669, __active_result_19671_in_alt_19682, __active_19666_in_alt_19689
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_19658 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_19658, G, damping, max_iter, tolerance, ) = kernel_2ed3807c6fee4f9eb20a49107573fea4(G, damping, max_iter, tolerance, _init_arg_19658)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_19658[]))), Int(_init_arg_19658[])))
    _init_arg_19658 = glam_release!(_init_arg_19658, glam_args)
    degree = glam_outdegree(G)
    _degree_19655 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(degree, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_19656 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_19664 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_19664, _degree_19655, _rank_19656, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_2b2b74bb0af1479eaf5f84acd84c1624(degree, damping, G, rank, max_iter, tolerance, _degree_19655, teleport, _rank_19656, rank_diff, iter, _condition_19664, finch_size(degree, 0), finch_size(rank, 0), finch_size(_degree_19655, 0), finch_size(_rank_19656, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_19664[]
        _condition_19664 = glam_release!(_condition_19664, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_19656, 0), ))
        _weight_prev_19665 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_19656, 0), ))
        _init_arg_19673 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_19673, _rank_19656, _weight_prev_19665, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_adadcafbe374486db4691258e446205a(_rank_19656, _degree_19655, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_19665, _init_arg_19673, finch_size(_rank_19656, 0), finch_size(weight, 0))
        _degree_19655 = glam_release!(_degree_19655, glam_args)
        rank = glam_release!(rank, glam_args)
        _active_19666 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_19673[]))), Int(_init_arg_19673[])))
        _init_arg_19673 = glam_release!(_init_arg_19673, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_19657 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_19664 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_19672 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_19666, _condition_19664, _init_arg_19672, _new_rank_19657, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_a4fa2933c29d43d9b4fdfa897d4cfa7f(G, weight, teleport, _rank_19656, iter, max_iter, tolerance, _active_19666, _weight_prev_19665, degree, new_rank, _new_rank_19657, rank_diff, rank, _condition_19664, _init_arg_19672, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_19656, 0), finch_size(new_rank, 0), finch_size(_new_rank_19657, 0))
        _rank_19656 = glam_release!(_rank_19656, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_19671 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_19672[]))), Int(_init_arg_19672[])))
        _init_arg_19672 = glam_release!(_init_arg_19672, glam_args)
        _init_arg_19675 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_19666, _active_result_19671, _condition_19664, _init_arg_19675, _new_rank_19657, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_5569fc07d78a47ae9a0de12e518df11d(_active_result_19671, _active_19666, _condition_19664, _new_rank_19657, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, _init_arg_19675)
        __active_result_19671_alt_19674 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_19675[]))), Int(_init_arg_19675[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_19675[])), Finch.PlusOneVector(Int64[])))
        _init_arg_19675 = glam_release!(_init_arg_19675, glam_args)
        __active_result_19671_in_dense_19676 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_19684 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_19671_alt_19674, __active_result_19671_in_dense_19676, _active_19666, _active_result_19671, _condition_19664, _init_arg_19684, _new_rank_19657, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_1daf22da2d8b4a3f8c85c6de79188c34(_active_19666, __active_result_19671_alt_19674, _active_result_19671, _condition_19664, _new_rank_19657, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_19671_in_dense_19676, _init_arg_19684)
        __active_19666_alt_19683 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_19684[]))), Int(_init_arg_19684[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_19684[])), Finch.PlusOneVector(Int64[])))
        _init_arg_19684 = glam_release!(_init_arg_19684, glam_args)
        __active_19666_in_dense_19685 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_in_dense_19676, _active_19666, _active_result_19671, _condition_19664, _new_rank_19657, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_2666b99ed978457f8dfdbf1d2930b581(__active_19666_alt_19683, __active_result_19671_alt_19674, __active_result_19671_in_dense_19676, _active_19666, _active_result_19671, _condition_19664, _new_rank_19657, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, __active_19666_in_dense_19685)
        while _condition_19664[]
            _condition_19664 = glam_release!(_condition_19664, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_19657, 0), ))
            __active_19666_est_19687 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            __active_19666_use_dense_19686 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_19666_alt_19683, __active_19666_use_dense_19686, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5da302261179436b941d415ba5c81546(_new_rank_19657, degree, __active_19666_alt_19683, _active_19666, __active_result_19671_alt_19674, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, iter, max_iter, rank, teleport, tolerance, weight, __active_19666_est_19687, __active_19666_use_dense_19686, finch_size(_new_rank_19657, 0))
            __active_19666_est_19687 = glam_release!(__active_19666_est_19687, glam_args)
            __active_19666_in_dense_19685 = glam_release!(__active_19666_in_dense_19685, glam_args)
            __active_result_19671_in_dense_19676 = glam_release!(__active_result_19671_in_dense_19676, glam_args)
            _new_rank_19657 = glam_release!(_new_rank_19657, glam_args)
            if __active_19666_use_dense_19686[]
                _active_19666 = glam_release!(_active_19666, glam_args)
                _active_19666 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_weight_prev_19665, 0), ))
                (__active_19666_alt_19683, __active_19666_use_dense_19686, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_93f70e202c6349ed8307d5f03636210e(_weight_prev_19665, weight, __active_19666_alt_19683, __active_19666_use_dense_19686, __active_result_19671_alt_19674, _active_result_19671, _new_rank_last_19667, G, degree, iter, max_iter, rank, teleport, tolerance, _active_19666, finch_size(_weight_prev_19665, 0))
            else
                __active_19666_alt_19683 = glam_release!(__active_19666_alt_19683, glam_args)
                __active_19666_alt_19683 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_19665, 0), ))
                (__active_19666_alt_19683, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_1fd1ee83fbb64b16b6c45eeb270f0b60(_weight_prev_19665, weight, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, G, degree, iter, max_iter, rank, teleport, tolerance, __active_19666_alt_19683, finch_size(_weight_prev_19665, 0))
                __active_19666_use_dense_19686 = glam_release!(__active_19666_use_dense_19686, glam_args)
                __active_19666_stored_19688 = glam_dimension_size(__active_19666_alt_19683, 0)
                __active_19666_use_dense_19686 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_19666_alt_19683, __active_19666_use_dense_19686, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_acd32f1bea384edbadbe9e3ae9fa0ae3(__active_19666_stored_19688, __active_19666_alt_19683, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_19666_use_dense_19686)
                __active_19666_stored_19688 = glam_release!(__active_19666_stored_19688, glam_args)
                if __active_19666_use_dense_19686[]
                    _active_19666 = glam_release!(_active_19666, glam_args)
                    _active_19666 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_19666_alt_19683, 0), ))
                    (__active_19666_alt_19683, __active_19666_use_dense_19686, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_0e418dce74054a2a9e08031360ffa5a5(__active_19666_alt_19683, __active_19666_use_dense_19686, __active_result_19671_alt_19674, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_19666, finch_size(__active_19666_alt_19683, 0))
                end
            end
            __active_19666_in_dense_19685 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_19666_use_dense_19686, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e04ec84447364a759ce61443e2b6766a(__active_19666_use_dense_19686, __active_19666_alt_19683, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_19666_in_dense_19685)
            if __active_19666_use_dense_19686[]
                __active_19666_use_dense_19686 = glam_release!(__active_19666_use_dense_19686, glam_args)
                (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d33d85b4864744fda7f769663bf46939(_active_19666, weight, _weight_prev_19665, __active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, _active_result_19671, _new_rank_last_19667, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_19666, 0))
                __active_19666_stored_19678 = glam_dimension_size(_active_19666, 0)
                _G_stored_19679 = glam_dimension_size(G, 1)
                __active_result_19671_est_19680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_result_19671_use_dense_19677 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_use_dense_19677, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ca1ac611676e4d819332032a84207e03(__active_19666_stored_19678, G, _G_stored_19679, _active_result_19671, __active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, _active_19666, _new_rank_last_19667, _weight_prev_19665, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_19671_est_19680, __active_result_19671_use_dense_19677)
                __active_19666_stored_19678 = glam_release!(__active_19666_stored_19678, glam_args)
                __active_result_19671_est_19680 = glam_release!(__active_result_19671_est_19680, glam_args)
                _G_stored_19679 = glam_release!(_G_stored_19679, glam_args)
                if __active_result_19671_use_dense_19677[]
                    _active_result_19671 = glam_release!(_active_result_19671, glam_args)
                    _active_result_19671 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_use_dense_19677, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8ab1069fb7ac47e39827565cae152534(_active_19666, G, __active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_use_dense_19677, _new_rank_last_19667, _weight_prev_19665, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_19671, finch_size(_active_19666, 0), finch_size(G, 1))
                else
                    __active_result_19671_alt_19674 = glam_release!(__active_result_19671_alt_19674, glam_args)
                    __active_result_19671_alt_19674 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_192ccd3d9c81444aaa96b91ec41b8234(_active_19666, G, __active_19666_alt_19683, __active_19666_in_dense_19685, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_19671_alt_19674, finch_size(_active_19666, 0), finch_size(G, 1))
                    __active_result_19671_use_dense_19677 = glam_release!(__active_result_19671_use_dense_19677, glam_args)
                    __active_result_19671_stored_19681 = glam_dimension_size(__active_result_19671_alt_19674, 0)
                    __active_result_19671_use_dense_19677 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_use_dense_19677, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c6883371db8b4d8f955ed5c308342884(__active_result_19671_stored_19681, __active_result_19671_alt_19674, __active_19666_alt_19683, __active_19666_in_dense_19685, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_19671_use_dense_19677)
                    __active_result_19671_stored_19681 = glam_release!(__active_result_19671_stored_19681, glam_args)
                    if __active_result_19671_use_dense_19677[]
                        _active_result_19671 = glam_release!(_active_result_19671, glam_args)
                        _active_result_19671 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_19671_alt_19674, 0), ))
                        (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_use_dense_19677, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_80baba0ef06744b0be2b0270979fa67a(__active_result_19671_alt_19674, __active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_use_dense_19677, _active_19666, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_19671, finch_size(__active_result_19671_alt_19674, 0))
                    end
                end
            else
                __active_19666_use_dense_19686 = glam_release!(__active_19666_use_dense_19686, glam_args)
                (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_64d735e7297541ab8a5267376d2f5139(__active_19666_alt_19683, weight, _weight_prev_19665, __active_19666_in_dense_19685, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_19666_alt_19683, 0))
                __active_19666_stored_19678 = glam_dimension_size(__active_19666_alt_19683, 0)
                _G_stored_19679 = glam_dimension_size(G, 1)
                __active_result_19671_est_19680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_result_19671_use_dense_19677 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_use_dense_19677, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ca1ac611676e4d819332032a84207e03(__active_19666_stored_19678, G, _G_stored_19679, _active_result_19671, __active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, _active_19666, _new_rank_last_19667, _weight_prev_19665, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_19671_est_19680, __active_result_19671_use_dense_19677)
                __active_19666_stored_19678 = glam_release!(__active_19666_stored_19678, glam_args)
                __active_result_19671_est_19680 = glam_release!(__active_result_19671_est_19680, glam_args)
                _G_stored_19679 = glam_release!(_G_stored_19679, glam_args)
                if __active_result_19671_use_dense_19677[]
                    _active_result_19671 = glam_release!(_active_result_19671, glam_args)
                    _active_result_19671 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_use_dense_19677, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_3cc302d7594e485aaf4733a0ce11240b(__active_19666_alt_19683, G, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_use_dense_19677, _active_19666, _new_rank_last_19667, _weight_prev_19665, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_19671, finch_size(__active_19666_alt_19683, 0), finch_size(G, 1))
                else
                    __active_result_19671_alt_19674 = glam_release!(__active_result_19671_alt_19674, glam_args)
                    __active_result_19671_alt_19674 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_873988fe991947e99390fbb935988198(__active_19666_alt_19683, G, __active_19666_in_dense_19685, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_19671_alt_19674, finch_size(__active_19666_alt_19683, 0), finch_size(G, 1))
                    __active_result_19671_use_dense_19677 = glam_release!(__active_result_19671_use_dense_19677, glam_args)
                    __active_result_19671_stored_19681 = glam_dimension_size(__active_result_19671_alt_19674, 0)
                    __active_result_19671_use_dense_19677 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_use_dense_19677, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c6883371db8b4d8f955ed5c308342884(__active_result_19671_stored_19681, __active_result_19671_alt_19674, __active_19666_alt_19683, __active_19666_in_dense_19685, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_19671_use_dense_19677)
                    __active_result_19671_stored_19681 = glam_release!(__active_result_19671_stored_19681, glam_args)
                    if __active_result_19671_use_dense_19677[]
                        _active_result_19671 = glam_release!(_active_result_19671, glam_args)
                        _active_result_19671 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_19671_alt_19674, 0), ))
                        (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_use_dense_19677, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_80baba0ef06744b0be2b0270979fa67a(__active_result_19671_alt_19674, __active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_use_dense_19677, _active_19666, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_19671, finch_size(__active_result_19671_alt_19674, 0))
                    end
                end
            end
            __active_result_19671_in_dense_19676 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_in_dense_19676, __active_result_19671_use_dense_19677, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_b9c047dddb354d739862ef1f79572ba6(__active_result_19671_use_dense_19677, __active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, _active_19666, _active_result_19671, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_19671_in_dense_19676)
            if __active_result_19671_use_dense_19677[]
                __active_result_19671_use_dense_19677 = glam_release!(__active_result_19671_use_dense_19677, glam_args)
                _new_rank_new_19668 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_19671, 0), ))
                _new_rank_merged_19669 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_19671, 0), ))
                (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_in_dense_19676, _active_19666, _active_result_19671, _new_rank_merged_19669, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_5ab80aaef74a4bcd970ed9ccd31ab84e(_active_result_19671, G, weight, _new_rank_last_19667, __active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_in_dense_19676, _active_19666, _weight_prev_19665, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_19668, _new_rank_merged_19669, finch_size(_active_result_19671, 0), finch_size(G, 0))
                _new_rank_last_19667 = glam_release!(_new_rank_last_19667, glam_args)
                _new_rank_new_19668 = glam_release!(_new_rank_new_19668, glam_args)
                weight = glam_release!(weight, glam_args)
            else
                __active_result_19671_use_dense_19677 = glam_release!(__active_result_19671_use_dense_19677, glam_args)
                _new_rank_new_19668 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_19671_alt_19674, 0), ))
                _new_rank_merged_19669 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_19671_alt_19674, 0), ))
                (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_in_dense_19676, _active_19666, _active_result_19671, _new_rank_merged_19669, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_f6dde96c499b41139c3295508bee16d9(__active_result_19671_alt_19674, G, weight, _new_rank_last_19667, __active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_in_dense_19676, _active_19666, _active_result_19671, _weight_prev_19665, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_19668, _new_rank_merged_19669, finch_size(__active_result_19671_alt_19674, 0), finch_size(G, 0))
                _new_rank_last_19667 = glam_release!(_new_rank_last_19667, glam_args)
                _new_rank_new_19668 = glam_release!(_new_rank_new_19668, glam_args)
                weight = glam_release!(weight, glam_args)
            end
            _new_rank_last_19667 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_19669, 0), ))
            _new_rank_19657 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_19669, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_19664 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_in_dense_19676, _active_19666, _active_result_19671, _condition_19664, _new_rank_19657, _new_rank_last_19667, _weight_prev_19665, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_79462757d7f44c50a409fea789417237(_new_rank_merged_19669, teleport, rank, iter, max_iter, tolerance, __active_19666_alt_19683, __active_19666_in_dense_19685, __active_result_19671_alt_19674, __active_result_19671_in_dense_19676, _active_19666, _active_result_19671, _weight_prev_19665, G, degree, _new_rank_last_19667, _new_rank_19657, rank_diff, _condition_19664, finch_size(_new_rank_merged_19669, 0), finch_size(rank, 0), finch_size(_new_rank_19657, 0))
            _new_rank_merged_19669 = glam_release!(_new_rank_merged_19669, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
        end
        _condition_19664 = glam_release!(_condition_19664, glam_args)
        __active_result_19671_in_alt_19682 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_19666_in_dense_19685, __active_result_19671_in_alt_19682, rank, ) = kernel_6760efee376c44d9aa6a60a64f69b430(__active_result_19671_in_dense_19676, __active_19666_in_dense_19685, rank, __active_result_19671_in_alt_19682)
        __active_19666_alt_19683 = glam_release!(__active_19666_alt_19683, glam_args)
        __active_result_19671_alt_19674 = glam_release!(__active_result_19671_alt_19674, glam_args)
        __active_result_19671_in_dense_19676 = glam_release!(__active_result_19671_in_dense_19676, glam_args)
        _active_19666 = glam_release!(_active_19666, glam_args)
        _active_result_19671 = glam_release!(_active_result_19671, glam_args)
        _new_rank_19657 = glam_release!(_new_rank_19657, glam_args)
        _new_rank_last_19667 = glam_release!(_new_rank_last_19667, glam_args)
        _weight_prev_19665 = glam_release!(_weight_prev_19665, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_19671_in_alt_19682[]
            __active_result_19671_in_alt_19682 = glam_release!(__active_result_19671_in_alt_19682, glam_args)
        else
            __active_result_19671_in_alt_19682 = glam_release!(__active_result_19671_in_alt_19682, glam_args)
        end
        __active_19666_in_alt_19689 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_19666_in_alt_19689, rank, ) = kernel_aaca4f1f37754e72a747258af54dfe66(__active_19666_in_dense_19685, rank, __active_19666_in_alt_19689)
        __active_19666_in_dense_19685 = glam_release!(__active_19666_in_dense_19685, glam_args)
        if __active_19666_in_alt_19689[]
            __active_19666_in_alt_19689 = glam_release!(__active_19666_in_alt_19689, glam_args)
        else
            __active_19666_in_alt_19689 = glam_release!(__active_19666_in_alt_19689, glam_args)
        end
        break
    end
    _condition_19664 = glam_release!(_condition_19664, glam_args)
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
