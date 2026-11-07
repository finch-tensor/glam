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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#24585 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#24585, G, damping, max_iter, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_38a0887d94ac4481b23ad8e9a3f6432c(v0,v1,v2,v3,v4)
        v4[] := finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 1
# arguments: degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #degree#24582 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#24583 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#24591 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#24591, #degree#24582, #rank#24583, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_5027256331a94693ae3ca599207df693(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16,v17)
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
# arguments: #rank#24583 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#24582 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#24600 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #degree#24582, #init_arg#24600, #rank#24583, #weight_prev#24592, G, degree, iter, max_iter, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_a2f7ecfbc9a94ddd94dc0c30baea3953(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        for v18 = 1:v11
            v8[v18] := (v0[v18] / v1[v18])
        end
        v9 .= 0.0
        for v19 = 1:v16
            v9[v19] <<Finch.initwrite(0.0)>>= v8[v19]
        end
        v10[] := finch_size(v8,0)
        return v1,v10,v0,v9,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#24583 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#24582 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#24584 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#24591 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#24599 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#24593, #condition#24591, #degree#24582, #init_arg#24599, #new_rank#24584, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_f4b7f6d8d8174fb1a460c778cddb23f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v25,v26)
        v11 .= 0.0
        for v28 = 1:v17
            if !isequal(v1[v28],0.0)
                for v29 = 1:v18
                    v11[v29] += (v0[v29,v28] * v1[v28])
                end
            end
        end
        for v30 = 1:v25
            v12[v30] := (v11[v30] + v2[])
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
        v15[] := Finch.and((v4[] < v5[]),(v13[] > v6[]))
        v16[] := finch_size(v12,0)
        return v7,v15,v8,v16,v12,v11,v9,v0,v10,v4,v5,v14,v2,v6
    end
end)

# block kernel 4
# arguments: #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#24591 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#24582 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#24584 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#24602 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#24593, #condition#24591, #degree#24582, #init_arg#24602, #new_rank#24584, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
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
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_cf3d8b3f335a4489b23b9ccc802c97d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := finch_size(v0,0)
        return v1,v2,v3,v14,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 5
# arguments: #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #condition#24591 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#24582 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#24584 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#24610 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #condition#24591, #degree#24582, #init_arg#24610, #new_rank#24584, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_7d37fd487a6b420f9717e0057256e4a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := true
        v15[] := finch_size(v0,0)
        return v1,v14,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 6
# arguments: ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#24591 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#24582 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#24584 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #condition#24591, #degree#24582, #new_rank#24584, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
    Finch.@finch_kernel function kernel_1494bc8967c8499db5ea397fc7bd2d3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v15,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 7
# arguments: #new_rank#24584 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#24582 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#24595 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#24596 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#24591 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #active#24593, #active_result#24598, #condition#24591, #new_rank#24584, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v24 = 1
        v25 = 1
        v26 = 1
        v28 = 1
        v33 = 1
        v34 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_4f4815cee50c40df9796f6a89a19e55a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v25,v26,v28,v33,v34,v36)
        for v37 = 1:v22
            v15[v37] := (v0[v37] / v1[v37])
        end
        for v38 = 1:v24
            v16[v38] := (abs((v2[v38] - v15[v38])) > (0.0001 * abs(v2[v38])))
        end
        for v39 = 1:v33
            if v16[v39]
                v2[v39] := v15[v39]
            end
        end
        v17 .= false
        for v40 = 1:v33
            if !isequal(v16[v40],false)
                for v41 = 1:v26
                    v17[v41] |= Finch.and(v16[v40],v3[v41,v40])
                end
            end
        end
        v18 .= 0.0
        for v42 = 1:v25
            if !isequal(v15[v42],0.0)
                for v43 = 1:v34
                    v18[v43] += (ifelse(v17[v43],1,0) * v3[v43,v42] * v15[v42])
                end
            end
        end
        for v44 = 1:v34
            v19[v44] := ifelse(v17[v44],v18[v44],v4[v44])
        end
        for v45 = 1:v36
            v0[v45] := (v19[v45] + v5[])
        end
        v20 .= 0.0
        for v46 = 1:v28
            v20[] += abs((v6[v46] - v0[v46]))
        end
        v6 .= 0.0
        for v47 = 1:v22
            v6[v47] <<Finch.initwrite(0.0)>>= v0[v47]
        end
        v7[] += 1
        v21[] := Finch.and((v7[] < v8[]),(v20[] > v9[]))
        return v10,v11,v12,v13,v16,v17,v21,v0,v19,v2,v3,v14,v7,v8,v6,v5,v9
    end
end)

# block kernel 8
# arguments: #new_rank#24584 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v25 = 1
    Finch.@finch_kernel function kernel_9d21b630157f4ad7854c055afcccd6a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        for v39 = 1:v25
            v24[v39] := (v0[v39] / v1[v39])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v1,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 9
# arguments: #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#24593_nnz#24614 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#24593_use_dense#24612 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#24593_to_sparse#24613 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_to_sparse#24613, ##active#24593_use_dense#24612, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_b3fd7de599934daea985ea26fe115801(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v38)
        for v39 = 1:v26
            v22[v39] := (abs((v0[v39] - v1[v39])) > (0.0001 * abs(v0[v39])))
        end
        v23 .= 0
        for v40 = 1:v38
            v23[] += !isequal(v22[v40],false)
        end
        v24[] := (v23[] > (0.1 * finch_size(v22,0)))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v2,v3,v4,v5,v6,v7,v8,v25,v24,v9,v10,v11,v12,v22,v13,v14,v0,v15,v16,v17,v18,v19,v20,v21,v1
    end
end)

# block kernel 10
# arguments: #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_use_dense#24612 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_use_dense#24612, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = 1
    Finch.@finch_kernel function kernel_f06dcacc36584cf084a25f6f2803258a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23 .= false
        for v37 = 1:v24
            if !isequal(v0[v37],false)
                v23[v37] <<Finch.initwrite(false)>>= v0[v37]
            end
        end
        return v1,v2,v3,v4,v5,v6,v23,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 11
# arguments: #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_9672ea11061440dea6941e990cffd74b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v36 = 1:v23
            if !isequal((abs((v0[v36] - v1[v36])) > (0.0001 * abs(v0[v36]))),false)
                v22[v36] <<Finch.initwrite(false)>>= (abs((v0[v36] - v1[v36])) > (0.0001 * abs(v0[v36])))
            end
        end
        return v2,v3,v4,v5,v6,v7,v22,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19,v20,v21,v1
    end
end)

# block kernel 12
# arguments: ##active#24593_stored#24615 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24593_use_dense#24612 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_use_dense#24612, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_40fc59c4fc46454ea12822fde0c0d678(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v1,v24,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 13
# arguments: ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_use_dense#24612 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_use_dense#24612, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v24 = 1
    Finch.@finch_kernel function kernel_c460b2a430d0442e8de9c6852c632c18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23 .= false
        for v37 = 1:v24
            v23[v37] <<Finch.initwrite(false)>>= v0[v37]
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v23,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 14
# arguments: ##active#24593_use_dense#24612 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active#24593_use_dense#24612, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_56327023c8404968a70af48b7078304f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v24,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 15
# arguments: #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = 1
    Finch.@finch_kernel function kernel_03ae79b6afc74cce86421737147e8205(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        for v37 = 1:v24
            if v0[v37]
                v2[v37] := v1[v37]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v2,v17,v18,v19,v20,v21,v22,v23,v1
    end
end)

# block kernel 16
# arguments: #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#24625 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24626 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24627 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, #G_T#24622, #G_stored#24624, #active#24593, #new_rank_last#24594, #push_pull_condition#24627, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aa54ba3b295f42f58f16b34f12d4032f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := (max(finch_size(v0,0),1) * max(min(finch_size(v1,0),v2[]),1))
        v23[] := (max(min(finch_size(v1,0),finch_size(v3,0)),1) * max(v4[],1))
        v24[] := (v22[] <= v23[])
        return v2,v5,v6,v7,v8,v9,v10,v11,v12,v0,v4,v1,v13,v24,v14,v3,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 17
# arguments: #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#25745 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.ShortCircuitScalar{false, Bool}()
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_84e421bb996a4fb7871e389e35593cfa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v22 .= false
        for v37 = 1:v25
            v23 .= false
            for v38 = 1:v24
                v23[] |= Finch.and(v0[v38],v1[v38,v37])
            end
            v22[v37] |= v23[]
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v0,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 18
# arguments: #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_e81d235f397743b7a3de3c5edef5bad7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v22 .= false
        for v36 = 1:v23
            if !isequal(v0[v36],false)
                for v37 = 1:v25
                    v22[v37] |= Finch.and(v0[v36],v1[v37,v36])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v22,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 19
# arguments: #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_nnz#24606 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#24598_use_dense#24604 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_to_sparse#24605 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_to_sparse#24605, ##active_result#24598_use_dense#24604, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = 1
    Finch.@finch_kernel function kernel_d9c3dc10d99f46a6a40606fed4dc4e2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v23 .= 0
        for v39 = 1:v26
            v23[] += !isequal(v0[v39],false)
        end
        v24[] := (v23[] > (0.1 * finch_size(v0,0)))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v25,v24,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 20
# arguments: #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_use_dense#24604 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_use_dense#24604, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = 1
    Finch.@finch_kernel function kernel_25310a84cb6a4655b21401717889adc4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23 .= false
        for v37 = 1:v24
            if !isequal(v0[v37],false)
                v23[v37] <<Finch.initwrite(false)>>= v0[v37]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v23,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 21
# arguments: #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24633 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #push_pull_condition#24633, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e7480a2373a6487189d60768be0173c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := (max(finch_size(v0,0),1) * max(min(finch_size(v1,0),v2[]),1))
        v23[] := (max(min(finch_size(v1,0),finch_size(v3,0)),1) * max(v4[],1))
        v24[] := (v22[] <= v23[])
        return v5,v2,v6,v7,v8,v9,v10,v11,v0,v4,v1,v12,v13,v24,v14,v3,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 22
# arguments: #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#25998 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.ShortCircuitScalar{false, Bool}()
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_831fe1d68ad24f5794e910efd85ebe47(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v22 .= false
        for v37 = 1:v25
            v23 .= false
            for v38 = 1:v24
                v23[] |= Finch.and(v0[v38],v1[v38,v37])
            end
            if !isequal(v23[],false)
                v22[v37] |= v23[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v22,v1,v10,v0,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 23
# arguments: #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_a7db2128234045dea22ce9d7ab486fa6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v22 .= false
        for v36 = 1:v23
            if !isequal(v0[v36],false)
                for v37 = 1:v25
                    if !isequal(Finch.and(v0[v36],v1[v37,v36]),false)
                        v22[v37] |= Finch.and(v0[v36],v1[v37,v36])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v22,v10,v11,v0,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 24
# arguments: ##active_result#24598_stored#24607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_use_dense#24604 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_use_dense#24604, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3fd04d8bd658412e96ba9e2f320a767f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v24,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 25
# arguments: ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_use_dense#24604 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_use_dense#24604, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v24 = 1
    Finch.@finch_kernel function kernel_038a58a5b98f4edeacc1c52037f498ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23 .= false
        for v37 = 1:v24
            v23[v37] <<Finch.initwrite(false)>>= v0[v37]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v23,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 26
# arguments: ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = 1
    Finch.@finch_kernel function kernel_6ce4ee0e1f7346b6b3121dcfe342dbdb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        for v37 = 1:v24
            if v0[v37]
                v2[v37] := v1[v37]
            end
        end
        return v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15,v16,v2,v17,v18,v19,v20,v21,v22,v23,v1
    end
end)

# block kernel 27
# arguments: #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###active#24593_alt#24609_stored#24635 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#24638 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24640 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, #G_T#24622, #G_stored#24624, #active#24593, #new_rank_last#24594, #push_pull_condition#24640, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_03145dc3173c4397b0ab2537542a033d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23[] := (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v24[] := (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v25[] := (v23[] <= v24[])
        return v5,v6,v2,v7,v8,v9,v10,v11,v12,v0,v4,v13,v14,v25,v15,v3,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 28
# arguments: ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#26312 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.ShortCircuitScalar{false, Bool}()
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_f3fd4e38b83b452994c3c1aa3fed14db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v22 .= false
        for v37 = 1:v25
            v23 .= false
            for v38 = 1:v24
                v23[] |= Finch.and(v0[Finch.follow(v38)],v1[v38,v37])
            end
            v22[v37] |= v23[]
        end
        return v2,v3,v4,v5,v6,v7,v0,v8,v9,v1,v10,v11,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 29
# arguments: ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_e11eab27b0af46509f8e05bfac7b72d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v22 .= false
        for v36 = 1:v23
            if !isequal(v0[v36],false)
                for v37 = 1:v25
                    v22[v37] |= Finch.and(v0[v36],v1[v37,v36])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v22,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 30
# arguments: #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_nnz#24606 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#24598_use_dense#24604 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_to_sparse#24605 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_to_sparse#24605, ##active_result#24598_use_dense#24604, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_d9c3dc10d99f46a6a40606fed4dc4e2e

# block kernel 31
# arguments: #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_use_dense#24604 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_use_dense#24604, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_25310a84cb6a4655b21401717889adc4

# block kernel 32
# arguments: #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###active#24593_alt#24609_stored#24642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#24645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24647 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #push_pull_condition#24647, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a1374c0d064040f8864577c011405af5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23[] := (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v24[] := (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v25[] := (v23[] <= v24[])
        return v5,v6,v7,v2,v8,v9,v10,v11,v0,v4,v12,v13,v14,v25,v15,v3,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 33
# arguments: ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#26629 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.ShortCircuitScalar{false, Bool}()
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_dbfabac4a0244b7fa52cce3b69c15dc2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v22 .= false
        for v37 = 1:v25
            v23 .= false
            for v38 = 1:v24
                v23[] |= Finch.and(v0[Finch.follow(v38)],v1[v38,v37])
            end
            if !isequal(v23[],false)
                v22[v37] |= v23[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v0,v8,v22,v1,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 34
# arguments: ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_f028d130264f47c8acbd42cd050b7436(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v22 .= false
        for v36 = 1:v23
            if !isequal(v0[v36],false)
                for v37 = 1:v25
                    if !isequal(Finch.and(v0[v36],v1[v37,v36]),false)
                        v22[v37] |= Finch.and(v0[v36],v1[v37,v36])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v0,v8,v22,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 35
# arguments: ##active_result#24598_stored#24607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_use_dense#24604 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_use_dense#24604, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_3fd04d8bd658412e96ba9e2f320a767f

# block kernel 36
# arguments: ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_use_dense#24604 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_use_dense#24604, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_038a58a5b98f4edeacc1c52037f498ae

# block kernel 37
# arguments: ##active_result#24598_use_dense#24604 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, ##active_result#24598_use_dense#24604, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fe2fe7b73c7343a29e78dbb38078f2f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v24,v0,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 38
# arguments: #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24653 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #push_pull_condition#24653, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7570bfebb9a74c63821aa9c7b950c75f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v25[] := (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(finch_size(v0,0),v5[]),1))
        v26[] := (v24[] <= v25[])
        return v6,v7,v8,v9,v2,v10,v11,v12,v13,v14,v1,v5,v15,v0,v16,v26,v17,v4,v18,v19,v20,v21,v22,v23,v3
    end
end)

# block kernel 39
# arguments: #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#24595 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#27018 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #new_rank_new#24595, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v25 = Finch.ShortCircuitScalar{0.0, Float64}()
        v26 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_6c5fe4d752eb48cfbcf928bd962a7988(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
        v24 .= 0.0
        for v40 = 1:v26
            if !isequal(v0[v40],false)
                v25 .= 0.0
                for v41 = 1:v28
                    v25[] += (ifelse(v0[v40],1,0) * v1[v41,v40] * v2[v41])
                end
                v24[v40] += v25[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v0,v15,v24,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 40
# arguments: #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#24595 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #new_rank_new#24595, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_30d5168bc16a46f7bcc9e55156241631(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0.0
        for v39 = 1:v26
            if !isequal(v2[v39],0.0)
                for v40 = 1:v25
                    v24[v40] += (ifelse(v0[v40],1,0) * v1[v40,v39] * v2[v39])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v24,v17,v1,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 41
# arguments: #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#24595 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#24596 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_merged#24596, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v25 = 1
    Finch.@finch_kernel function kernel_b1a7a5758e8c47dca08c6ff445ffcec3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        for v39 = 1:v25
            v24[v39] := ifelse(v0[v39],v1[v39],v2[v39])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v24,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 42
# arguments: ###active_result#24598_alt#24601_stored#24660 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24657 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24659 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #push_pull_condition#24659, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a14877163b7747b9a3036e4c4736e126(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v25[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v26[] := (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(v0[],v5[]),1))
        v27[] := (v25[] <= v26[])
        return v6,v7,v8,v9,v10,v2,v11,v12,v13,v14,v1,v5,v15,v16,v17,v27,v18,v4,v19,v20,v21,v22,v23,v24,v3
    end
end)

# block kernel 43
# arguments: ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#24595 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#27287 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #new_rank_new#24595, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v25 = Finch.ShortCircuitScalar{0.0, Float64}()
        v26 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_d55c152028604b8fab9e4bd4a24862ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
        v24 .= 0.0
        for v40 = 1:v26
            if !isequal(v0[v40],false)
                v25 .= 0.0
                for v41 = 1:v28
                    v25[] += (ifelse(v0[v40],1,0) * v1[v41,v40] * v2[v41])
                end
                v24[v40] += v25[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v1,v12,v13,v14,v15,v24,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 44
# arguments: ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#24595 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_last#24594, #new_rank_new#24595, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_67c8e0d0c4e443c7a166e0f6b044478b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0.0
        for v39 = 1:v26
            if !isequal(v2[v39],0.0)
                for v40 = 1:v25
                    v24[v40] += (ifelse(v0[Finch.follow(v40)],1,0) * v1[v40,v39] * v2[v39])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v24,v17,v1,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 45
# arguments: ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_new#24595 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#24596 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #new_rank_merged#24596, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v25 = 1
    Finch.@finch_kernel function kernel_bfaa57ef720d40fdac624ed125bb60c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24 .= 0.0
        for v39 = 1:v25
            v24[v39] <<Finch.initwrite(0.0)>>= ifelse(v0[v39],v1[v39],v2[v39])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v24,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 46
# arguments: #new_rank_merged#24596 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24622_stored#24623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24628_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24634_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24641_stored#24643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24648_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24654_stored#24655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24593_alt#24609 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24598_alt#24601 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24622 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24593 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24598 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#24592 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24594 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#24584 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#24591 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24622_stored#24623, ##G_T#24628_stored#24629, ##G_T#24634_stored#24636, ##G_T#24641_stored#24643, ##G_T#24648_stored#24649, ##G_T#24654_stored#24655, ##active#24593_alt#24609, ##active#24593_in_dense#24611, ##active_result#24598_alt#24601, ##active_result#24598_in_dense#24603, #G_T#24622, #G_stored#24624, #active#24593, #active_result#24598, #condition#24591, #new_rank#24584, #new_rank_last#24594, #weight_prev#24592, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = 1
        v28 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_8cbb7b40e8194902829a3453394fdd2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v40)
        v23 .= 0.0
        for v41 = 1:v27
            v23[v41] <<Finch.initwrite(0.0)>>= v0[v41]
        end
        for v42 = 1:v27
            v24[v42] := (v0[v42] + v1[])
        end
        v25 .= 0.0
        for v43 = 1:v28
            v25[] += abs((v2[v43] - v24[v43]))
        end
        v2 .= 0.0
        for v44 = 1:v40
            v2[v44] <<Finch.initwrite(0.0)>>= v24[v44]
        end
        v3[] += 1
        v26[] := Finch.and((v3[] < v4[]),(v25[] > v5[]))
        return v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v26,v24,v23,v20,v21,v22,v3,v4,v2,v1,v5
    end
end)

# block kernel 47
# arguments: ##active_result#24598_in_dense#24603 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24598_in_alt#24608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24593_in_dense#24611, ##active_result#24598_in_alt#24608, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_48b4b07e53994078b646bd0e2f91451f(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 48
# arguments: ##active#24593_in_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24593_in_alt#24616 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24593_in_alt#24616, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_00338fba04ce4ac7bad337140bdfe8c8(v0,v1,v2)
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
    local _init_arg_24585, rank, degree, _degree_24582, teleport, _rank_24583, rank_diff, iter, _condition_24591, weight, _weight_prev_24592, _init_arg_24600, _active_24593, new_rank, _new_rank_24584, _init_arg_24599, _new_rank_last_24594, _active_result_24598, _init_arg_24602, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _init_arg_24610, __active_24593_alt_24609, __active_24593_in_dense_24611, _new_rank_new_24595, _new_rank_merged_24596, _G_T_24622, _G_stored_24624, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_nnz_24614, __active_24593_use_dense_24612, __active_24593_to_sparse_24613, __active_24593_stored_24615, _push_pull_cost_24625, _push_pull_cost_24626, _push_pull_condition_24627, _short_circuit_25745, __active_result_24598_nnz_24606, __active_result_24598_use_dense_24604, __active_result_24598_to_sparse_24605, _push_pull_cost_24631, _push_pull_cost_24632, _push_pull_condition_24633, _short_circuit_25998, __active_result_24598_stored_24607, ___active_24593_alt_24609_stored_24635, _push_pull_cost_24638, _push_pull_cost_24639, _push_pull_condition_24640, _short_circuit_26312, ___active_24593_alt_24609_stored_24642, _push_pull_cost_24645, _push_pull_cost_24646, _push_pull_condition_24647, _short_circuit_26629, _push_pull_cost_24651, _push_pull_cost_24652, _push_pull_condition_24653, _short_circuit_27018, ___active_result_24598_alt_24601_stored_24660, _push_pull_cost_24657, _push_pull_cost_24658, _push_pull_condition_24659, _short_circuit_27287, __active_result_24598_in_alt_24608, __active_24593_in_alt_24616
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_24585 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_24585, G, damping, max_iter, tolerance, ) = kernel_38a0887d94ac4481b23ad8e9a3f6432c(G, damping, max_iter, tolerance, _init_arg_24585)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24585[]))), Int(_init_arg_24585[])))
    _init_arg_24585 = glam_release!(_init_arg_24585, glam_args)
    degree = glam_outdegree(G)
    _degree_24582 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(degree, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_24583 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_24591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_24591, _degree_24582, _rank_24583, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_5027256331a94693ae3ca599207df693(degree, damping, G, rank, max_iter, tolerance, _degree_24582, teleport, _rank_24583, rank_diff, iter, _condition_24591, finch_size(degree, 0), finch_size(rank, 0), finch_size(_degree_24582, 0), finch_size(_rank_24583, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_24591[]
        _condition_24591 = glam_release!(_condition_24591, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_24583, 0), ))
        _weight_prev_24592 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_24583, 0), ))
        _init_arg_24600 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_degree_24582, _init_arg_24600, _rank_24583, _weight_prev_24592, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_a2f7ecfbc9a94ddd94dc0c30baea3953(_rank_24583, _degree_24582, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_24592, _init_arg_24600, finch_size(_rank_24583, 0), finch_size(weight, 0))
        rank = glam_release!(rank, glam_args)
        _active_24593 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24600[]))), Int(_init_arg_24600[])))
        _init_arg_24600 = glam_release!(_init_arg_24600, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_24584 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_24591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_24599 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_24593, _condition_24591, _degree_24582, _init_arg_24599, _new_rank_24584, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_f4b7f6d8d8174fb1a460c778cddb23f2(G, weight, teleport, _rank_24583, iter, max_iter, tolerance, _active_24593, _degree_24582, _weight_prev_24592, degree, new_rank, _new_rank_24584, rank_diff, rank, _condition_24591, _init_arg_24599, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_24583, 0), finch_size(new_rank, 0), finch_size(_new_rank_24584, 0))
        _rank_24583 = glam_release!(_rank_24583, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_24598 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24599[]))), Int(_init_arg_24599[])))
        _init_arg_24599 = glam_release!(_init_arg_24599, glam_args)
        _init_arg_24602 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_24593, _condition_24591, _degree_24582, _init_arg_24602, _new_rank_24584, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_cf3d8b3f335a4489b23b9ccc802c97d4(_active_result_24598, _active_24593, _condition_24591, _degree_24582, _new_rank_24584, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, _init_arg_24602)
        _active_result_24598 = glam_release!(_active_result_24598, glam_args)
        __active_result_24598_alt_24601 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24602[]))), Int(_init_arg_24602[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_24602[])), Finch.PlusOneVector(Int64[])))
        _init_arg_24602 = glam_release!(_init_arg_24602, glam_args)
        __active_result_24598_in_dense_24603 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_24610 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _condition_24591, _degree_24582, _init_arg_24610, _new_rank_24584, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_7d37fd487a6b420f9717e0057256e4a8(_active_24593, __active_result_24598_alt_24601, _condition_24591, _degree_24582, _new_rank_24584, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_24598_in_dense_24603, _init_arg_24610)
        _active_24593 = glam_release!(_active_24593, glam_args)
        __active_24593_alt_24609 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24610[]))), Int(_init_arg_24610[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_24610[])), Finch.PlusOneVector(Int64[])))
        _init_arg_24610 = glam_release!(_init_arg_24610, glam_args)
        __active_24593_in_dense_24611 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _condition_24591, _degree_24582, _new_rank_24584, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_1494bc8967c8499db5ea397fc7bd2d3b(__active_24593_alt_24609, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _condition_24591, _degree_24582, _new_rank_24584, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, __active_24593_in_dense_24611)
        while _condition_24591[]
            _condition_24591 = glam_release!(_condition_24591, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_24584, 0), ))
            _active_24593 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_new_rank_24584, 0), ))
            _active_result_24598 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_new_rank_24584, 0), ))
            _new_rank_new_24595 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_24584, 0), ))
            _new_rank_merged_24596 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_24584, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_24591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_24594, glam_args)
            (__active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _active_24593, _active_result_24598, _condition_24591, _new_rank_24584, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_4f4815cee50c40df9796f6a89a19e55a(_new_rank_24584, _degree_24582, _weight_prev_24592, G, _new_rank_last_24594, teleport, rank, iter, max_iter, tolerance, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, degree, weight, _active_24593, _active_result_24598, _new_rank_new_24595, _new_rank_merged_24596, rank_diff, _condition_24591, finch_size(_new_rank_24584, 0), finch_size(_weight_prev_24592, 0), finch_size(G, 0), finch_size(G, 1), finch_size(rank, 0), finch_size(_active_24593, 0), finch_size(_active_result_24598, 0), finch_size(_new_rank_merged_24596, 0))
            _degree_24582 = glam_release!(_degree_24582, glam_args)
            _new_rank_new_24595 = glam_release!(_new_rank_new_24595, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
            weight = glam_release!(weight, glam_args)
            _G_T_24622 = glam_transpose(G, (1, 0,))
            _G_stored_24624 = glam_dimension_size(G, 1)
            __G_T_24622_stored_24623 = glam_dimension_size(_G_T_24622, 1)
            __G_T_24628_stored_24629 = glam_dimension_size(_G_T_24622, 1)
            __G_T_24634_stored_24636 = glam_dimension_size(_G_T_24622, 1)
            __G_T_24641_stored_24643 = glam_dimension_size(_G_T_24622, 1)
            __G_T_24648_stored_24649 = glam_dimension_size(_G_T_24622, 1)
            __G_T_24654_stored_24655 = glam_dimension_size(_G_T_24622, 1)
            while _condition_24591[]
                _condition_24591 = glam_release!(_condition_24591, glam_args)
                weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_24584, 0), ))
                (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_9d21b630157f4ad7854c055afcccd6a6(_new_rank_24584, degree, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, iter, max_iter, rank, teleport, tolerance, weight, finch_size(_new_rank_24584, 0))
                _new_rank_24584 = glam_release!(_new_rank_24584, glam_args)
                if __active_24593_in_dense_24611[]
                    __active_24593_in_dense_24611 = glam_release!(__active_24593_in_dense_24611, glam_args)
                    _active_24593 = glam_release!(_active_24593, glam_args)
                    _active_24593 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_weight_prev_24592, 0), ))
                    __active_24593_nnz_24614 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_24593_use_dense_24612 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_24593_to_sparse_24613 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_to_sparse_24613, __active_24593_use_dense_24612, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_b3fd7de599934daea985ea26fe115801(_weight_prev_24592, weight, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_result_24598, _new_rank_last_24594, G, degree, iter, max_iter, rank, teleport, tolerance, _active_24593, __active_24593_nnz_24614, __active_24593_use_dense_24612, __active_24593_to_sparse_24613, finch_size(_weight_prev_24592, 0), finch_size(_active_24593, 0))
                    __active_24593_nnz_24614 = glam_release!(__active_24593_nnz_24614, glam_args)
                    if __active_24593_to_sparse_24613[]
                        __active_24593_to_sparse_24613 = glam_release!(__active_24593_to_sparse_24613, glam_args)
                        __active_24593_alt_24609 = glam_release!(__active_24593_alt_24609, glam_args)
                        __active_24593_alt_24609 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_24593, 0), ))
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_use_dense_24612, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_f06dcacc36584cf084a25f6f2803258a(_active_24593, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_use_dense_24612, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_24593_alt_24609, finch_size(_active_24593, 0))
                    else
                        __active_24593_to_sparse_24613 = glam_release!(__active_24593_to_sparse_24613, glam_args)
                    end
                else
                    __active_24593_in_dense_24611 = glam_release!(__active_24593_in_dense_24611, glam_args)
                    __active_24593_alt_24609 = glam_release!(__active_24593_alt_24609, glam_args)
                    __active_24593_alt_24609 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_24592, 0), ))
                    (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_9672ea11061440dea6941e990cffd74b(_weight_prev_24592, weight, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, G, degree, iter, max_iter, rank, teleport, tolerance, __active_24593_alt_24609, finch_size(_weight_prev_24592, 0))
                    __active_24593_stored_24615 = glam_dimension_size(__active_24593_alt_24609, 0)
                    __active_24593_use_dense_24612 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_use_dense_24612, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_40fc59c4fc46454ea12822fde0c0d678(__active_24593_stored_24615, __active_24593_alt_24609, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_24593_use_dense_24612)
                    __active_24593_stored_24615 = glam_release!(__active_24593_stored_24615, glam_args)
                    if __active_24593_use_dense_24612[]
                        _active_24593 = glam_release!(_active_24593, glam_args)
                        _active_24593 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_24593_alt_24609, 0), ))
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_use_dense_24612, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c460b2a430d0442e8de9c6852c632c18(__active_24593_alt_24609, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_use_dense_24612, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_24593, finch_size(__active_24593_alt_24609, 0))
                    end
                end
                __active_24593_in_dense_24611 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_24593_use_dense_24612, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_56327023c8404968a70af48b7078304f(__active_24593_use_dense_24612, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_24593_in_dense_24611)
                if __active_24593_use_dense_24612[]
                    __active_24593_use_dense_24612 = glam_release!(__active_24593_use_dense_24612, glam_args)
                    (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_03ae79b6afc74cce86421737147e8205(_active_24593, weight, _weight_prev_24592, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_result_24598, _new_rank_last_24594, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_24593, 0))
                    if __active_result_24598_in_dense_24603[]
                        __active_result_24598_in_dense_24603 = glam_release!(__active_result_24598_in_dense_24603, glam_args)
                        _push_pull_cost_24625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_cost_24626 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_condition_24627 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _new_rank_last_24594, _push_pull_condition_24627, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_aa54ba3b295f42f58f16b34f12d4032f(_G_T_24622, _active_24593, __G_T_24622_stored_24623, G, _G_stored_24624, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_24625, _push_pull_cost_24626, _push_pull_condition_24627)
                        _active_result_24598 = glam_release!(_active_result_24598, glam_args)
                        _push_pull_cost_24625 = glam_release!(_push_pull_cost_24625, glam_args)
                        _push_pull_cost_24626 = glam_release!(_push_pull_cost_24626, glam_args)
                        if _push_pull_condition_24627[]
                            _push_pull_condition_24627 = glam_release!(_push_pull_condition_24627, glam_args)
                            _active_result_24598 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_24622, 0), ))
                            _short_circuit_25745 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_84e421bb996a4fb7871e389e35593cfa(_active_24593, _G_T_24622, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_stored_24624, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_24598, _short_circuit_25745, finch_size(_active_24593, 0), finch_size(_G_T_24622, 0))
                            _short_circuit_25745 = glam_release!(_short_circuit_25745, glam_args)
                        else
                            _push_pull_condition_24627 = glam_release!(_push_pull_condition_24627, glam_args)
                            _active_result_24598 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e81d235f397743b7a3de3c5edef5bad7(_active_24593, G, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_24598, finch_size(_active_24593, 0), finch_size(G, 1))
                        end
                        __active_result_24598_nnz_24606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_24598_use_dense_24604 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_24598_to_sparse_24605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_to_sparse_24605, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d9c3dc10d99f46a6a40606fed4dc4e2e(_active_result_24598, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24598_nnz_24606, __active_result_24598_use_dense_24604, __active_result_24598_to_sparse_24605, finch_size(_active_result_24598, 0))
                        __active_result_24598_nnz_24606 = glam_release!(__active_result_24598_nnz_24606, glam_args)
                        if __active_result_24598_to_sparse_24605[]
                            __active_result_24598_to_sparse_24605 = glam_release!(__active_result_24598_to_sparse_24605, glam_args)
                            __active_result_24598_alt_24601 = glam_release!(__active_result_24598_alt_24601, glam_args)
                            __active_result_24598_alt_24601 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_24598, 0), ))
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25310a84cb6a4655b21401717889adc4(_active_result_24598, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24598_alt_24601, finch_size(_active_result_24598, 0))
                        else
                            __active_result_24598_to_sparse_24605 = glam_release!(__active_result_24598_to_sparse_24605, glam_args)
                        end
                    else
                        __active_result_24598_in_dense_24603 = glam_release!(__active_result_24598_in_dense_24603, glam_args)
                        _push_pull_cost_24631 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_cost_24632 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_condition_24633 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _push_pull_condition_24633, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e7480a2373a6487189d60768be0173c2(_G_T_24622, _active_24593, __G_T_24628_stored_24629, G, _G_stored_24624, __G_T_24622_stored_24623, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_24631, _push_pull_cost_24632, _push_pull_condition_24633)
                        __active_result_24598_alt_24601 = glam_release!(__active_result_24598_alt_24601, glam_args)
                        _push_pull_cost_24631 = glam_release!(_push_pull_cost_24631, glam_args)
                        _push_pull_cost_24632 = glam_release!(_push_pull_cost_24632, glam_args)
                        if _push_pull_condition_24633[]
                            _push_pull_condition_24633 = glam_release!(_push_pull_condition_24633, glam_args)
                            __active_result_24598_alt_24601 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_24622, 0), ))
                            _short_circuit_25998 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_831fe1d68ad24f5794e910efd85ebe47(_active_24593, _G_T_24622, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, _G_stored_24624, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24598_alt_24601, _short_circuit_25998, finch_size(_active_24593, 0), finch_size(_G_T_24622, 0))
                            _short_circuit_25998 = glam_release!(_short_circuit_25998, glam_args)
                        else
                            _push_pull_condition_24633 = glam_release!(_push_pull_condition_24633, glam_args)
                            __active_result_24598_alt_24601 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a7db2128234045dea22ce9d7ab486fa6(_active_24593, G, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, _G_T_24622, _G_stored_24624, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24598_alt_24601, finch_size(_active_24593, 0), finch_size(G, 1))
                        end
                        __active_result_24598_stored_24607 = glam_dimension_size(__active_result_24598_alt_24601, 0)
                        __active_result_24598_use_dense_24604 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_3fd04d8bd658412e96ba9e2f320a767f(__active_result_24598_stored_24607, __active_result_24598_alt_24601, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24598_use_dense_24604)
                        __active_result_24598_stored_24607 = glam_release!(__active_result_24598_stored_24607, glam_args)
                        if __active_result_24598_use_dense_24604[]
                            _active_result_24598 = glam_release!(_active_result_24598, glam_args)
                            _active_result_24598 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_24598_alt_24601, 0), ))
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_038a58a5b98f4edeacc1c52037f498ae(__active_result_24598_alt_24601, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_24598, finch_size(__active_result_24598_alt_24601, 0))
                        end
                    end
                else
                    __active_24593_use_dense_24612 = glam_release!(__active_24593_use_dense_24612, glam_args)
                    (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_6ce4ee0e1f7346b6b3121dcfe342dbdb(__active_24593_alt_24609, weight, _weight_prev_24592, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_24593_alt_24609, 0))
                    if __active_result_24598_in_dense_24603[]
                        __active_result_24598_in_dense_24603 = glam_release!(__active_result_24598_in_dense_24603, glam_args)
                        ___active_24593_alt_24609_stored_24635 = glam_dimension_size(__active_24593_alt_24609, 0)
                        _active_result_24598 = glam_release!(_active_result_24598, glam_args)
                        _push_pull_cost_24638 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_cost_24639 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_condition_24640 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _new_rank_last_24594, _push_pull_condition_24640, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_03145dc3173c4397b0ab2537542a033d(_G_T_24622, ___active_24593_alt_24609_stored_24635, __G_T_24634_stored_24636, G, _G_stored_24624, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _active_24593, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_24638, _push_pull_cost_24639, _push_pull_condition_24640)
                        ___active_24593_alt_24609_stored_24635 = glam_release!(___active_24593_alt_24609_stored_24635, glam_args)
                        _push_pull_cost_24638 = glam_release!(_push_pull_cost_24638, glam_args)
                        _push_pull_cost_24639 = glam_release!(_push_pull_cost_24639, glam_args)
                        if _push_pull_condition_24640[]
                            _push_pull_condition_24640 = glam_release!(_push_pull_condition_24640, glam_args)
                            _active_result_24598 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_24622, 0), ))
                            _short_circuit_26312 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_f3fd4e38b83b452994c3c1aa3fed14db(__active_24593_alt_24609, _G_T_24622, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_stored_24624, _active_24593, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_24598, _short_circuit_26312, finch_size(__active_24593_alt_24609, 0), finch_size(_G_T_24622, 0))
                            _short_circuit_26312 = glam_release!(_short_circuit_26312, glam_args)
                        else
                            _push_pull_condition_24640 = glam_release!(_push_pull_condition_24640, glam_args)
                            _active_result_24598 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e11eab27b0af46509f8e05bfac7b72d9(__active_24593_alt_24609, G, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_24598, finch_size(__active_24593_alt_24609, 0), finch_size(G, 1))
                        end
                        __active_result_24598_nnz_24606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_24598_use_dense_24604 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_24598_to_sparse_24605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_to_sparse_24605, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d9c3dc10d99f46a6a40606fed4dc4e2e(_active_result_24598, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24598_nnz_24606, __active_result_24598_use_dense_24604, __active_result_24598_to_sparse_24605, finch_size(_active_result_24598, 0))
                        __active_result_24598_nnz_24606 = glam_release!(__active_result_24598_nnz_24606, glam_args)
                        if __active_result_24598_to_sparse_24605[]
                            __active_result_24598_to_sparse_24605 = glam_release!(__active_result_24598_to_sparse_24605, glam_args)
                            __active_result_24598_alt_24601 = glam_release!(__active_result_24598_alt_24601, glam_args)
                            __active_result_24598_alt_24601 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_24598, 0), ))
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25310a84cb6a4655b21401717889adc4(_active_result_24598, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24598_alt_24601, finch_size(_active_result_24598, 0))
                        else
                            __active_result_24598_to_sparse_24605 = glam_release!(__active_result_24598_to_sparse_24605, glam_args)
                        end
                    else
                        __active_result_24598_in_dense_24603 = glam_release!(__active_result_24598_in_dense_24603, glam_args)
                        ___active_24593_alt_24609_stored_24642 = glam_dimension_size(__active_24593_alt_24609, 0)
                        __active_result_24598_alt_24601 = glam_release!(__active_result_24598_alt_24601, glam_args)
                        _push_pull_cost_24645 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_cost_24646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_condition_24647 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _push_pull_condition_24647, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a1374c0d064040f8864577c011405af5(_G_T_24622, ___active_24593_alt_24609_stored_24642, __G_T_24641_stored_24643, G, _G_stored_24624, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_24645, _push_pull_cost_24646, _push_pull_condition_24647)
                        ___active_24593_alt_24609_stored_24642 = glam_release!(___active_24593_alt_24609_stored_24642, glam_args)
                        _push_pull_cost_24645 = glam_release!(_push_pull_cost_24645, glam_args)
                        _push_pull_cost_24646 = glam_release!(_push_pull_cost_24646, glam_args)
                        if _push_pull_condition_24647[]
                            _push_pull_condition_24647 = glam_release!(_push_pull_condition_24647, glam_args)
                            __active_result_24598_alt_24601 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_24622, 0), ))
                            _short_circuit_26629 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_dbfabac4a0244b7fa52cce3b69c15dc2(__active_24593_alt_24609, _G_T_24622, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_in_dense_24611, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24598_alt_24601, _short_circuit_26629, finch_size(__active_24593_alt_24609, 0), finch_size(_G_T_24622, 0))
                            _short_circuit_26629 = glam_release!(_short_circuit_26629, glam_args)
                        else
                            _push_pull_condition_24647 = glam_release!(_push_pull_condition_24647, glam_args)
                            __active_result_24598_alt_24601 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_f028d130264f47c8acbd42cd050b7436(__active_24593_alt_24609, G, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_in_dense_24611, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24598_alt_24601, finch_size(__active_24593_alt_24609, 0), finch_size(G, 1))
                        end
                        __active_result_24598_stored_24607 = glam_dimension_size(__active_result_24598_alt_24601, 0)
                        __active_result_24598_use_dense_24604 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_3fd04d8bd658412e96ba9e2f320a767f(__active_result_24598_stored_24607, __active_result_24598_alt_24601, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24598_use_dense_24604)
                        __active_result_24598_stored_24607 = glam_release!(__active_result_24598_stored_24607, glam_args)
                        if __active_result_24598_use_dense_24604[]
                            _active_result_24598 = glam_release!(_active_result_24598, glam_args)
                            _active_result_24598 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_24598_alt_24601, 0), ))
                            (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_038a58a5b98f4edeacc1c52037f498ae(__active_result_24598_alt_24601, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_24598, finch_size(__active_result_24598_alt_24601, 0))
                        end
                    end
                end
                __active_result_24598_in_dense_24603 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, __active_result_24598_use_dense_24604, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_fe2fe7b73c7343a29e78dbb38078f2f0(__active_result_24598_use_dense_24604, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24598_in_dense_24603)
                if __active_result_24598_use_dense_24604[]
                    __active_result_24598_use_dense_24604 = glam_release!(__active_result_24598_use_dense_24604, glam_args)
                    _push_pull_cost_24651 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_24652 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_24653 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _push_pull_condition_24653, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7570bfebb9a74c63821aa9c7b950c75f(_active_result_24598, _G_T_24622, __G_T_24648_stored_24649, weight, G, _G_stored_24624, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _active_24593, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_24651, _push_pull_cost_24652, _push_pull_condition_24653)
                    _push_pull_cost_24651 = glam_release!(_push_pull_cost_24651, glam_args)
                    _push_pull_cost_24652 = glam_release!(_push_pull_cost_24652, glam_args)
                    if _push_pull_condition_24653[]
                        _push_pull_condition_24653 = glam_release!(_push_pull_condition_24653, glam_args)
                        _new_rank_new_24595 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_24598, 0), ))
                        _short_circuit_27018 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _new_rank_new_24595, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_6c5fe4d752eb48cfbcf928bd962a7988(_active_result_24598, _G_T_24622, weight, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_stored_24624, _active_24593, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_24595, _short_circuit_27018, finch_size(_active_result_24598, 0), finch_size(_G_T_24622, 1))
                        _short_circuit_27018 = glam_release!(_short_circuit_27018, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_24653 = glam_release!(_push_pull_condition_24653, glam_args)
                        _new_rank_new_24595 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_24598, 0), ))
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _new_rank_new_24595, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_30d5168bc16a46f7bcc9e55156241631(_active_result_24598, G, weight, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_24595, finch_size(_active_result_24598, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_24596 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_24598, 0), ))
                    (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_merged_24596, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_b1a7a5758e8c47dca08c6ff445ffcec3(_active_result_24598, _new_rank_new_24595, _new_rank_last_24594, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_24596, finch_size(_active_result_24598, 0))
                    _new_rank_last_24594 = glam_release!(_new_rank_last_24594, glam_args)
                    _new_rank_new_24595 = glam_release!(_new_rank_new_24595, glam_args)
                else
                    __active_result_24598_use_dense_24604 = glam_release!(__active_result_24598_use_dense_24604, glam_args)
                    ___active_result_24598_alt_24601_stored_24660 = glam_dimension_size(__active_result_24598_alt_24601, 0)
                    _push_pull_cost_24657 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_24658 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_24659 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _push_pull_condition_24659, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a14877163b7747b9a3036e4c4736e126(___active_result_24598_alt_24601_stored_24660, _G_T_24622, __G_T_24654_stored_24655, weight, G, _G_stored_24624, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_24657, _push_pull_cost_24658, _push_pull_condition_24659)
                    ___active_result_24598_alt_24601_stored_24660 = glam_release!(___active_result_24598_alt_24601_stored_24660, glam_args)
                    _push_pull_cost_24657 = glam_release!(_push_pull_cost_24657, glam_args)
                    _push_pull_cost_24658 = glam_release!(_push_pull_cost_24658, glam_args)
                    if _push_pull_condition_24659[]
                        _push_pull_condition_24659 = glam_release!(_push_pull_condition_24659, glam_args)
                        _new_rank_new_24595 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_24598_alt_24601, 0), ))
                        _short_circuit_27287 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _new_rank_new_24595, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_d55c152028604b8fab9e4bd4a24862ff(__active_result_24598_alt_24601, _G_T_24622, weight, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_in_dense_24603, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_24595, _short_circuit_27287, finch_size(__active_result_24598_alt_24601, 0), finch_size(_G_T_24622, 1))
                        _short_circuit_27287 = glam_release!(_short_circuit_27287, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_24659 = glam_release!(_push_pull_condition_24659, glam_args)
                        _new_rank_new_24595 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_24598_alt_24601, 0), ))
                        (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _new_rank_new_24595, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_67c8e0d0c4e443c7a166e0f6b044478b(__active_result_24598_alt_24601, G, weight, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_last_24594, _weight_prev_24592, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_24595, finch_size(__active_result_24598_alt_24601, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_24596 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_24598_alt_24601, 0), ))
                    (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _new_rank_merged_24596, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_bfaa57ef720d40fdac624ed125bb60c4(__active_result_24598_alt_24601, _new_rank_new_24595, _new_rank_last_24594, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_24596, finch_size(__active_result_24598_alt_24601, 0))
                    _new_rank_last_24594 = glam_release!(_new_rank_last_24594, glam_args)
                    _new_rank_new_24595 = glam_release!(_new_rank_new_24595, glam_args)
                end
                _new_rank_last_24594 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_24596, 0), ))
                _new_rank_24584 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_24596, 0), ))
                rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _condition_24591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _condition_24591, _new_rank_24584, _new_rank_last_24594, _weight_prev_24592, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_8cbb7b40e8194902829a3453394fdd2c(_new_rank_merged_24596, teleport, rank, iter, max_iter, tolerance, __G_T_24622_stored_24623, __G_T_24628_stored_24629, __G_T_24634_stored_24636, __G_T_24641_stored_24643, __G_T_24648_stored_24649, __G_T_24654_stored_24655, __active_24593_alt_24609, __active_24593_in_dense_24611, __active_result_24598_alt_24601, __active_result_24598_in_dense_24603, _G_T_24622, _G_stored_24624, _active_24593, _active_result_24598, _weight_prev_24592, G, degree, _new_rank_last_24594, _new_rank_24584, rank_diff, _condition_24591, finch_size(_new_rank_merged_24596, 0), finch_size(rank, 0), finch_size(_new_rank_24584, 0))
                _new_rank_merged_24596 = glam_release!(_new_rank_merged_24596, glam_args)
                rank_diff = glam_release!(rank_diff, glam_args)
            end
            _condition_24591 = glam_release!(_condition_24591, glam_args)
            break
        end
        _condition_24591 = glam_release!(_condition_24591, glam_args)
        __active_result_24598_in_alt_24608 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_24593_in_dense_24611, __active_result_24598_in_alt_24608, rank, ) = kernel_48b4b07e53994078b646bd0e2f91451f(__active_result_24598_in_dense_24603, __active_24593_in_dense_24611, rank, __active_result_24598_in_alt_24608)
        __active_24593_alt_24609 = glam_release!(__active_24593_alt_24609, glam_args)
        __active_result_24598_alt_24601 = glam_release!(__active_result_24598_alt_24601, glam_args)
        __active_result_24598_in_dense_24603 = glam_release!(__active_result_24598_in_dense_24603, glam_args)
        _active_24593 = glam_release!(_active_24593, glam_args)
        _active_result_24598 = glam_release!(_active_result_24598, glam_args)
        _degree_24582 = glam_release!(_degree_24582, glam_args)
        _new_rank_24584 = glam_release!(_new_rank_24584, glam_args)
        _new_rank_last_24594 = glam_release!(_new_rank_last_24594, glam_args)
        _weight_prev_24592 = glam_release!(_weight_prev_24592, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_24598_in_alt_24608[]
            __active_result_24598_in_alt_24608 = glam_release!(__active_result_24598_in_alt_24608, glam_args)
        else
            __active_result_24598_in_alt_24608 = glam_release!(__active_result_24598_in_alt_24608, glam_args)
        end
        __active_24593_in_alt_24616 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_24593_in_alt_24616, rank, ) = kernel_00338fba04ce4ac7bad337140bdfe8c8(__active_24593_in_dense_24611, rank, __active_24593_in_alt_24616)
        __active_24593_in_dense_24611 = glam_release!(__active_24593_in_dense_24611, glam_args)
        if __active_24593_in_alt_24616[]
            __active_24593_in_alt_24616 = glam_release!(__active_24593_in_alt_24616, glam_args)
        else
            __active_24593_in_alt_24616 = glam_release!(__active_24593_in_alt_24616, glam_args)
        end
        break
    end
    _condition_24591 = glam_release!(_condition_24591, glam_args)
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
