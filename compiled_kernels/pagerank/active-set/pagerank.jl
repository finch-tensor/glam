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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#23153 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#23153, G, damping, max_iter, tolerance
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
# arguments: degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #degree#23150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#23151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23159 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#23159, #degree#23150, #rank#23151, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #rank#23151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#23150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#23168 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #degree#23150, #init_arg#23168, #rank#23151, #weight_prev#23160, G, degree, iter, max_iter, teleport, tolerance, weight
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#23151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#23150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#23152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#23159 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#23167 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#23161, #condition#23159, #degree#23150, #init_arg#23167, #new_rank#23152, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#23159 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#23150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#23152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#23170 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#23161, #condition#23159, #degree#23150, #init_arg#23170, #new_rank#23152, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #condition#23159 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#23150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#23152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#23178 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #condition#23159, #degree#23150, #init_arg#23178, #new_rank#23152, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#23159 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#23150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#23152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #condition#23159, #degree#23150, #new_rank#23152, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #new_rank#23152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#23150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#23163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#23164 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#23159 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #condition#23159, #new_rank#23152, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #new_rank#23152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = 1
    Finch.@finch_kernel function kernel_4bca914fae15420191c95c4064692c8c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v29 = 1:v17
            v16[v29] := (v0[v29] / v1[v29])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 9
# arguments: #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#23161_nnz#23182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#23161_use_dense#23180 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#23161_to_sparse#23181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_alt#23177, ##active#23161_to_sparse#23181, ##active#23161_use_dense#23180, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_9bdaadeb55f04b3b9b6abb050aa51d4f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v28)
        for v29 = 1:v18
            v14[v29] := (abs((v0[v29] - v1[v29])) > (0.0001 * abs(v0[v29])))
        end
        v15 .= 0
        for v30 = 1:v28
            v15[] += !isequal(v14[v30],false)
        end
        v16[] := (v15[] > (0.1 * finch_size(v14,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v17,v16,v3,v4,v14,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

# block kernel 10
# arguments: #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#23161_use_dense#23180 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#23161_alt#23177, ##active#23161_use_dense#23180, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
    Finch.@finch_kernel function kernel_1148898065274efc9de436b199b91f69(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v27 = 1:v16
            if !isequal(v0[v27],false)
                v15[v27] <<Finch.initwrite(false)>>= v0[v27]
            end
        end
        return v15,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 11
# arguments: #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#23161_alt#23177, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_3a2c849045ae43d799625f8d334fe8c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            if !isequal((abs((v0[v26] - v1[v26])) > (0.0001 * abs(v0[v26]))),false)
                v14[v26] <<Finch.initwrite(false)>>= (abs((v0[v26] - v1[v26])) > (0.0001 * abs(v0[v26])))
            end
        end
        return v14,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

# block kernel 12
# arguments: ##active#23161_stored#23183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#23161_use_dense#23180 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_alt#23177, ##active#23161_use_dense#23180, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_a00af737166449f2ac2820be98fcab51(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 13
# arguments: ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_use_dense#23180 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#23161_alt#23177, ##active#23161_use_dense#23180, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_f558a9c81c694244b1b34647eeffa3b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v27 = 1:v16
            v15[v27] <<Finch.initwrite(false)>>= v0[v27]
        end
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 14
# arguments: ##active#23161_use_dense#23180 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active#23161_use_dense#23180, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
    Finch.@finch_kernel function kernel_45d5885448824bae8881450d1a11798d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 15
# arguments: #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = 1
    Finch.@finch_kernel function kernel_245c9b95eb174571b8b6022a1fe2df8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v27 = 1:v16
            if v0[v27]
                v2[v27] := v1[v27]
            end
        end
        return v3,v4,v5,v6,v0,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15,v1
    end
end)

# block kernel 16
# arguments: #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_nnz#23174 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#23166_use_dense#23172 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_to_sparse#23173 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_to_sparse#23173, ##active_result#23166_use_dense#23172, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v20 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_b6ce1362185e48a9903062c47f6e8785(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v28)
        v14 .= false
        for v29 = 1:v18
            if !isequal(v0[v29],false)
                for v30 = 1:v20
                    v14[v30] |= Finch.and(v0[v29],v1[v30,v29])
                end
            end
        end
        v15 .= 0
        for v31 = 1:v28
            v15[] += !isequal(v14[v31],false)
        end
        v16[] := (v15[] > (0.1 * finch_size(v14,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v4,v17,v16,v0,v14,v5,v6,v1,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 17
# arguments: #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_use_dense#23172 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_use_dense#23172, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_ba8188ebd1a04eaa85206e36dbbca39c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v27 = 1:v16
            if !isequal(v0[v27],false)
                v15[v27] <<Finch.initwrite(false)>>= v0[v27]
            end
        end
        return v1,v2,v15,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 18
# arguments: #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_4765b1c12993419b8e4ec12aa0720c4a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

# block kernel 19
# arguments: ##active_result#23166_stored#23175 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#23166_use_dense#23172 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_use_dense#23172, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_19c03141e39644988c543b1fbc12db34(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v16,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 20
# arguments: ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_use_dense#23172 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_use_dense#23172, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_80c9f46d3c904050811bb35cf9c99d27(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v27 = 1:v16
            v15[v27] <<Finch.initwrite(false)>>= v0[v27]
        end
        return v1,v2,v0,v3,v4,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 21
# arguments: ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = 1
    Finch.@finch_kernel function kernel_f757cf5a5d5240d382aa62aa8f18b9ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v27 = 1:v16
            if v0[v27]
                v2[v27] := v1[v27]
            end
        end
        return v0,v3,v4,v5,v6,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15,v1
    end
end)

# block kernel 22
# arguments: ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_nnz#23174 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#23166_use_dense#23172 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_to_sparse#23173 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_to_sparse#23173, ##active_result#23166_use_dense#23172, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v20 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_a93149efd388418d9c3245e2922e461a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v28)
        v14 .= false
        for v29 = 1:v18
            if !isequal(v0[v29],false)
                for v30 = 1:v20
                    v14[v30] |= Finch.and(v0[v29],v1[v30,v29])
                end
            end
        end
        v15 .= 0
        for v31 = 1:v28
            v15[] += !isequal(v14[v31],false)
        end
        v16[] := (v15[] > (0.1 * finch_size(v14,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v0,v2,v3,v17,v16,v4,v14,v5,v6,v1,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 23
# arguments: #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_use_dense#23172 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_use_dense#23172, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_ba8188ebd1a04eaa85206e36dbbca39c

# block kernel 24
# arguments: ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_94319e198e104808b2968d1b3f5bc193(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

# block kernel 25
# arguments: ##active_result#23166_stored#23175 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#23166_use_dense#23172 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_use_dense#23172, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_19c03141e39644988c543b1fbc12db34

# block kernel 26
# arguments: ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_use_dense#23172 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_use_dense#23172, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_80c9f46d3c904050811bb35cf9c99d27

# block kernel 27
# arguments: ##active_result#23166_use_dense#23172 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, ##active_result#23166_use_dense#23172, #active#23161, #active_result#23166, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_8c1c419d83e449c080c43c8c1202e2a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v16,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 28
# arguments: #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#23163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#23164 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #new_rank_merged#23164, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_378fd8b585404e1f970f7e0b576f7c80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

# block kernel 29
# arguments: ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#23163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#23164 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #new_rank_merged#23164, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_08e3cf9f9de84a3a8b72205dd6a63fda(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

# block kernel 30
# arguments: #new_rank_merged#23164 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#23161_alt#23177 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#23166_alt#23169 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#23161 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#23166 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#23160 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#23162 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#23152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#23159 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_alt#23177, ##active#23161_in_dense#23179, ##active_result#23166_alt#23169, ##active_result#23166_in_dense#23171, #active#23161, #active_result#23166, #condition#23159, #new_rank#23152, #new_rank_last#23162, #weight_prev#23160, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_aa547060485b49d88895252e59257ef2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v30)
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

# block kernel 31
# arguments: ##active_result#23166_in_dense#23171 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#23166_in_alt#23176 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_in_dense#23179, ##active_result#23166_in_alt#23176, rank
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

# block kernel 32
# arguments: ##active#23161_in_dense#23179 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#23161_in_alt#23184 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#23161_in_alt#23184, rank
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
    local _init_arg_23153, rank, degree, _degree_23150, teleport, _rank_23151, rank_diff, iter, _condition_23159, weight, _weight_prev_23160, _init_arg_23168, _active_23161, new_rank, _new_rank_23152, _init_arg_23167, _new_rank_last_23162, _active_result_23166, _init_arg_23170, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _init_arg_23178, __active_23161_alt_23177, __active_23161_in_dense_23179, _new_rank_new_23163, _new_rank_merged_23164, __active_23161_nnz_23182, __active_23161_use_dense_23180, __active_23161_to_sparse_23181, __active_23161_stored_23183, __active_result_23166_nnz_23174, __active_result_23166_use_dense_23172, __active_result_23166_to_sparse_23173, __active_result_23166_stored_23175, __active_result_23166_in_alt_23176, __active_23161_in_alt_23184
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_23153 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_23153, G, damping, max_iter, tolerance, ) = kernel_38a0887d94ac4481b23ad8e9a3f6432c(G, damping, max_iter, tolerance, _init_arg_23153)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_23153[]))), Int(_init_arg_23153[])))
    _init_arg_23153 = glam_release!(_init_arg_23153, glam_args)
    degree = glam_outdegree(G)
    _degree_23150 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(degree, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_23151 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_23159 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_23159, _degree_23150, _rank_23151, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_5027256331a94693ae3ca599207df693(degree, damping, G, rank, max_iter, tolerance, _degree_23150, teleport, _rank_23151, rank_diff, iter, _condition_23159, finch_size(degree, 0), finch_size(rank, 0), finch_size(_degree_23150, 0), finch_size(_rank_23151, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_23159[]
        _condition_23159 = glam_release!(_condition_23159, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_23151, 0), ))
        _weight_prev_23160 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_23151, 0), ))
        _init_arg_23168 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_degree_23150, _init_arg_23168, _rank_23151, _weight_prev_23160, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_a2f7ecfbc9a94ddd94dc0c30baea3953(_rank_23151, _degree_23150, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_23160, _init_arg_23168, finch_size(_rank_23151, 0), finch_size(weight, 0))
        rank = glam_release!(rank, glam_args)
        _active_23161 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_23168[]))), Int(_init_arg_23168[])))
        _init_arg_23168 = glam_release!(_init_arg_23168, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_23152 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_23159 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_23167 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_23161, _condition_23159, _degree_23150, _init_arg_23167, _new_rank_23152, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_f4b7f6d8d8174fb1a460c778cddb23f2(G, weight, teleport, _rank_23151, iter, max_iter, tolerance, _active_23161, _degree_23150, _weight_prev_23160, degree, new_rank, _new_rank_23152, rank_diff, rank, _condition_23159, _init_arg_23167, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_23151, 0), finch_size(new_rank, 0), finch_size(_new_rank_23152, 0))
        _rank_23151 = glam_release!(_rank_23151, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_23166 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_23167[]))), Int(_init_arg_23167[])))
        _init_arg_23167 = glam_release!(_init_arg_23167, glam_args)
        _init_arg_23170 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_23161, _condition_23159, _degree_23150, _init_arg_23170, _new_rank_23152, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_cf3d8b3f335a4489b23b9ccc802c97d4(_active_result_23166, _active_23161, _condition_23159, _degree_23150, _new_rank_23152, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, _init_arg_23170)
        _active_result_23166 = glam_release!(_active_result_23166, glam_args)
        __active_result_23166_alt_23169 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_23170[]))), Int(_init_arg_23170[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_23170[])), Finch.PlusOneVector(Int64[])))
        _init_arg_23170 = glam_release!(_init_arg_23170, glam_args)
        __active_result_23166_in_dense_23171 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_23178 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _condition_23159, _degree_23150, _init_arg_23178, _new_rank_23152, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_7d37fd487a6b420f9717e0057256e4a8(_active_23161, __active_result_23166_alt_23169, _condition_23159, _degree_23150, _new_rank_23152, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_23166_in_dense_23171, _init_arg_23178)
        _active_23161 = glam_release!(_active_23161, glam_args)
        __active_23161_alt_23177 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_23178[]))), Int(_init_arg_23178[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_23178[])), Finch.PlusOneVector(Int64[])))
        _init_arg_23178 = glam_release!(_init_arg_23178, glam_args)
        __active_23161_in_dense_23179 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _condition_23159, _degree_23150, _new_rank_23152, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_1494bc8967c8499db5ea397fc7bd2d3b(__active_23161_alt_23177, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _condition_23159, _degree_23150, _new_rank_23152, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, __active_23161_in_dense_23179)
        while _condition_23159[]
            _condition_23159 = glam_release!(_condition_23159, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_23152, 0), ))
            _active_23161 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_new_rank_23152, 0), ))
            _active_result_23166 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_new_rank_23152, 0), ))
            _new_rank_new_23163 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_23152, 0), ))
            _new_rank_merged_23164 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_23152, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_23159 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_23162, glam_args)
            (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _condition_23159, _new_rank_23152, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_4f4815cee50c40df9796f6a89a19e55a(_new_rank_23152, _degree_23150, _weight_prev_23160, G, _new_rank_last_23162, teleport, rank, iter, max_iter, tolerance, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, degree, weight, _active_23161, _active_result_23166, _new_rank_new_23163, _new_rank_merged_23164, rank_diff, _condition_23159, finch_size(_new_rank_23152, 0), finch_size(_weight_prev_23160, 0), finch_size(G, 0), finch_size(G, 1), finch_size(rank, 0), finch_size(_active_23161, 0), finch_size(_active_result_23166, 0), finch_size(_new_rank_merged_23164, 0))
            _degree_23150 = glam_release!(_degree_23150, glam_args)
            _new_rank_new_23163 = glam_release!(_new_rank_new_23163, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
            weight = glam_release!(weight, glam_args)
            while _condition_23159[]
                _condition_23159 = glam_release!(_condition_23159, glam_args)
                weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_23152, 0), ))
                (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_4bca914fae15420191c95c4064692c8c(_new_rank_23152, degree, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, iter, max_iter, rank, teleport, tolerance, weight, finch_size(_new_rank_23152, 0))
                _new_rank_23152 = glam_release!(_new_rank_23152, glam_args)
                if __active_23161_in_dense_23179[]
                    __active_23161_in_dense_23179 = glam_release!(__active_23161_in_dense_23179, glam_args)
                    _active_23161 = glam_release!(_active_23161, glam_args)
                    _active_23161 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_weight_prev_23160, 0), ))
                    __active_23161_nnz_23182 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_23161_use_dense_23180 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_23161_to_sparse_23181 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_23161_alt_23177, __active_23161_to_sparse_23181, __active_23161_use_dense_23180, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_9bdaadeb55f04b3b9b6abb050aa51d4f(_weight_prev_23160, weight, __active_23161_alt_23177, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_result_23166, _new_rank_last_23162, G, degree, iter, max_iter, rank, teleport, tolerance, _active_23161, __active_23161_nnz_23182, __active_23161_use_dense_23180, __active_23161_to_sparse_23181, finch_size(_weight_prev_23160, 0), finch_size(_active_23161, 0))
                    __active_23161_nnz_23182 = glam_release!(__active_23161_nnz_23182, glam_args)
                    if __active_23161_to_sparse_23181[]
                        __active_23161_to_sparse_23181 = glam_release!(__active_23161_to_sparse_23181, glam_args)
                        __active_23161_alt_23177 = glam_release!(__active_23161_alt_23177, glam_args)
                        __active_23161_alt_23177 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_23161, 0), ))
                        (__active_23161_alt_23177, __active_23161_use_dense_23180, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_1148898065274efc9de436b199b91f69(_active_23161, __active_23161_use_dense_23180, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_23161_alt_23177, finch_size(_active_23161, 0))
                    else
                        __active_23161_to_sparse_23181 = glam_release!(__active_23161_to_sparse_23181, glam_args)
                    end
                else
                    __active_23161_in_dense_23179 = glam_release!(__active_23161_in_dense_23179, glam_args)
                    __active_23161_alt_23177 = glam_release!(__active_23161_alt_23177, glam_args)
                    __active_23161_alt_23177 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_23160, 0), ))
                    (__active_23161_alt_23177, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_3a2c849045ae43d799625f8d334fe8c2(_weight_prev_23160, weight, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, G, degree, iter, max_iter, rank, teleport, tolerance, __active_23161_alt_23177, finch_size(_weight_prev_23160, 0))
                    __active_23161_stored_23183 = glam_dimension_size(__active_23161_alt_23177, 0)
                    __active_23161_use_dense_23180 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_23161_alt_23177, __active_23161_use_dense_23180, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a00af737166449f2ac2820be98fcab51(__active_23161_stored_23183, __active_23161_alt_23177, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_23161_use_dense_23180)
                    __active_23161_stored_23183 = glam_release!(__active_23161_stored_23183, glam_args)
                    if __active_23161_use_dense_23180[]
                        _active_23161 = glam_release!(_active_23161, glam_args)
                        _active_23161 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_23161_alt_23177, 0), ))
                        (__active_23161_alt_23177, __active_23161_use_dense_23180, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_f558a9c81c694244b1b34647eeffa3b5(__active_23161_alt_23177, __active_23161_use_dense_23180, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_23161, finch_size(__active_23161_alt_23177, 0))
                    end
                end
                __active_23161_in_dense_23179 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_23161_use_dense_23180, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_45d5885448824bae8881450d1a11798d(__active_23161_use_dense_23180, __active_23161_alt_23177, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_23161_in_dense_23179)
                if __active_23161_use_dense_23180[]
                    __active_23161_use_dense_23180 = glam_release!(__active_23161_use_dense_23180, glam_args)
                    (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_245c9b95eb174571b8b6022a1fe2df8a(_active_23161, weight, _weight_prev_23160, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_result_23166, _new_rank_last_23162, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_23161, 0))
                    if __active_result_23166_in_dense_23171[]
                        __active_result_23166_in_dense_23171 = glam_release!(__active_result_23166_in_dense_23171, glam_args)
                        _active_result_23166 = glam_release!(_active_result_23166, glam_args)
                        _active_result_23166 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        __active_result_23166_nnz_23174 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_23166_use_dense_23172 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_23166_to_sparse_23173 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_to_sparse_23173, __active_result_23166_use_dense_23172, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_b6ce1362185e48a9903062c47f6e8785(_active_23161, G, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, _new_rank_last_23162, _weight_prev_23160, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_23166, __active_result_23166_nnz_23174, __active_result_23166_use_dense_23172, __active_result_23166_to_sparse_23173, finch_size(_active_23161, 0), finch_size(G, 1), finch_size(_active_result_23166, 0))
                        __active_result_23166_nnz_23174 = glam_release!(__active_result_23166_nnz_23174, glam_args)
                        if __active_result_23166_to_sparse_23173[]
                            __active_result_23166_to_sparse_23173 = glam_release!(__active_result_23166_to_sparse_23173, glam_args)
                            __active_result_23166_alt_23169 = glam_release!(__active_result_23166_alt_23169, glam_args)
                            __active_result_23166_alt_23169 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_23166, 0), ))
                            (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_use_dense_23172, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ba8188ebd1a04eaa85206e36dbbca39c(_active_result_23166, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_use_dense_23172, _active_23161, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_23166_alt_23169, finch_size(_active_result_23166, 0))
                        else
                            __active_result_23166_to_sparse_23173 = glam_release!(__active_result_23166_to_sparse_23173, glam_args)
                        end
                    else
                        __active_result_23166_in_dense_23171 = glam_release!(__active_result_23166_in_dense_23171, glam_args)
                        __active_result_23166_alt_23169 = glam_release!(__active_result_23166_alt_23169, glam_args)
                        __active_result_23166_alt_23169 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_4765b1c12993419b8e4ec12aa0720c4a(_active_23161, G, __active_23161_alt_23177, __active_23161_in_dense_23179, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_23166_alt_23169, finch_size(_active_23161, 0), finch_size(G, 1))
                        __active_result_23166_stored_23175 = glam_dimension_size(__active_result_23166_alt_23169, 0)
                        __active_result_23166_use_dense_23172 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_use_dense_23172, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_19c03141e39644988c543b1fbc12db34(__active_result_23166_stored_23175, __active_result_23166_alt_23169, __active_23161_alt_23177, __active_23161_in_dense_23179, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_23166_use_dense_23172)
                        __active_result_23166_stored_23175 = glam_release!(__active_result_23166_stored_23175, glam_args)
                        if __active_result_23166_use_dense_23172[]
                            _active_result_23166 = glam_release!(_active_result_23166, glam_args)
                            _active_result_23166 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_23166_alt_23169, 0), ))
                            (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_use_dense_23172, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_80c9f46d3c904050811bb35cf9c99d27(__active_result_23166_alt_23169, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_use_dense_23172, _active_23161, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_23166, finch_size(__active_result_23166_alt_23169, 0))
                        end
                    end
                else
                    __active_23161_use_dense_23180 = glam_release!(__active_23161_use_dense_23180, glam_args)
                    (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_f757cf5a5d5240d382aa62aa8f18b9ca(__active_23161_alt_23177, weight, _weight_prev_23160, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_last_23162, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_23161_alt_23177, 0))
                    if __active_result_23166_in_dense_23171[]
                        __active_result_23166_in_dense_23171 = glam_release!(__active_result_23166_in_dense_23171, glam_args)
                        _active_result_23166 = glam_release!(_active_result_23166, glam_args)
                        _active_result_23166 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        __active_result_23166_nnz_23174 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_23166_use_dense_23172 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_23166_to_sparse_23173 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_to_sparse_23173, __active_result_23166_use_dense_23172, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a93149efd388418d9c3245e2922e461a(__active_23161_alt_23177, G, __active_23161_in_dense_23179, __active_result_23166_alt_23169, _active_23161, _new_rank_last_23162, _weight_prev_23160, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_23166, __active_result_23166_nnz_23174, __active_result_23166_use_dense_23172, __active_result_23166_to_sparse_23173, finch_size(__active_23161_alt_23177, 0), finch_size(G, 1), finch_size(_active_result_23166, 0))
                        __active_result_23166_nnz_23174 = glam_release!(__active_result_23166_nnz_23174, glam_args)
                        if __active_result_23166_to_sparse_23173[]
                            __active_result_23166_to_sparse_23173 = glam_release!(__active_result_23166_to_sparse_23173, glam_args)
                            __active_result_23166_alt_23169 = glam_release!(__active_result_23166_alt_23169, glam_args)
                            __active_result_23166_alt_23169 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_23166, 0), ))
                            (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_use_dense_23172, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ba8188ebd1a04eaa85206e36dbbca39c(_active_result_23166, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_use_dense_23172, _active_23161, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_23166_alt_23169, finch_size(_active_result_23166, 0))
                        else
                            __active_result_23166_to_sparse_23173 = glam_release!(__active_result_23166_to_sparse_23173, glam_args)
                        end
                    else
                        __active_result_23166_in_dense_23171 = glam_release!(__active_result_23166_in_dense_23171, glam_args)
                        __active_result_23166_alt_23169 = glam_release!(__active_result_23166_alt_23169, glam_args)
                        __active_result_23166_alt_23169 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_94319e198e104808b2968d1b3f5bc193(__active_23161_alt_23177, G, __active_23161_in_dense_23179, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_23166_alt_23169, finch_size(__active_23161_alt_23177, 0), finch_size(G, 1))
                        __active_result_23166_stored_23175 = glam_dimension_size(__active_result_23166_alt_23169, 0)
                        __active_result_23166_use_dense_23172 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_use_dense_23172, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_19c03141e39644988c543b1fbc12db34(__active_result_23166_stored_23175, __active_result_23166_alt_23169, __active_23161_alt_23177, __active_23161_in_dense_23179, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_23166_use_dense_23172)
                        __active_result_23166_stored_23175 = glam_release!(__active_result_23166_stored_23175, glam_args)
                        if __active_result_23166_use_dense_23172[]
                            _active_result_23166 = glam_release!(_active_result_23166, glam_args)
                            _active_result_23166 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_23166_alt_23169, 0), ))
                            (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_use_dense_23172, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_80c9f46d3c904050811bb35cf9c99d27(__active_result_23166_alt_23169, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_use_dense_23172, _active_23161, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_23166, finch_size(__active_result_23166_alt_23169, 0))
                        end
                    end
                end
                __active_result_23166_in_dense_23171 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, __active_result_23166_use_dense_23172, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8c1c419d83e449c080c43c8c1202e2a9(__active_result_23166_use_dense_23172, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, _active_23161, _active_result_23166, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_23166_in_dense_23171)
                if __active_result_23166_use_dense_23172[]
                    __active_result_23166_use_dense_23172 = glam_release!(__active_result_23166_use_dense_23172, glam_args)
                    _new_rank_new_23163 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_23166, 0), ))
                    _new_rank_merged_23164 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_23166, 0), ))
                    (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_merged_23164, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_378fd8b585404e1f970f7e0b576f7c80(_active_result_23166, G, weight, _new_rank_last_23162, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _weight_prev_23160, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_23163, _new_rank_merged_23164, finch_size(_active_result_23166, 0), finch_size(G, 0))
                    _new_rank_last_23162 = glam_release!(_new_rank_last_23162, glam_args)
                    _new_rank_new_23163 = glam_release!(_new_rank_new_23163, glam_args)
                    weight = glam_release!(weight, glam_args)
                else
                    __active_result_23166_use_dense_23172 = glam_release!(__active_result_23166_use_dense_23172, glam_args)
                    _new_rank_new_23163 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_23166_alt_23169, 0), ))
                    _new_rank_merged_23164 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_23166_alt_23169, 0), ))
                    (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _new_rank_merged_23164, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_08e3cf9f9de84a3a8b72205dd6a63fda(__active_result_23166_alt_23169, G, weight, _new_rank_last_23162, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _weight_prev_23160, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_23163, _new_rank_merged_23164, finch_size(__active_result_23166_alt_23169, 0), finch_size(G, 0))
                    _new_rank_last_23162 = glam_release!(_new_rank_last_23162, glam_args)
                    _new_rank_new_23163 = glam_release!(_new_rank_new_23163, glam_args)
                    weight = glam_release!(weight, glam_args)
                end
                _new_rank_last_23162 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_23164, 0), ))
                _new_rank_23152 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_23164, 0), ))
                rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _condition_23159 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _condition_23159, _new_rank_23152, _new_rank_last_23162, _weight_prev_23160, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_aa547060485b49d88895252e59257ef2(_new_rank_merged_23164, teleport, rank, iter, max_iter, tolerance, __active_23161_alt_23177, __active_23161_in_dense_23179, __active_result_23166_alt_23169, __active_result_23166_in_dense_23171, _active_23161, _active_result_23166, _weight_prev_23160, G, degree, _new_rank_last_23162, _new_rank_23152, rank_diff, _condition_23159, finch_size(_new_rank_merged_23164, 0), finch_size(rank, 0), finch_size(_new_rank_23152, 0))
                _new_rank_merged_23164 = glam_release!(_new_rank_merged_23164, glam_args)
                rank_diff = glam_release!(rank_diff, glam_args)
            end
            _condition_23159 = glam_release!(_condition_23159, glam_args)
            break
        end
        _condition_23159 = glam_release!(_condition_23159, glam_args)
        __active_result_23166_in_alt_23176 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_23161_in_dense_23179, __active_result_23166_in_alt_23176, rank, ) = kernel_48b4b07e53994078b646bd0e2f91451f(__active_result_23166_in_dense_23171, __active_23161_in_dense_23179, rank, __active_result_23166_in_alt_23176)
        __active_23161_alt_23177 = glam_release!(__active_23161_alt_23177, glam_args)
        __active_result_23166_alt_23169 = glam_release!(__active_result_23166_alt_23169, glam_args)
        __active_result_23166_in_dense_23171 = glam_release!(__active_result_23166_in_dense_23171, glam_args)
        _active_23161 = glam_release!(_active_23161, glam_args)
        _active_result_23166 = glam_release!(_active_result_23166, glam_args)
        _degree_23150 = glam_release!(_degree_23150, glam_args)
        _new_rank_23152 = glam_release!(_new_rank_23152, glam_args)
        _new_rank_last_23162 = glam_release!(_new_rank_last_23162, glam_args)
        _weight_prev_23160 = glam_release!(_weight_prev_23160, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_23166_in_alt_23176[]
            __active_result_23166_in_alt_23176 = glam_release!(__active_result_23166_in_alt_23176, glam_args)
        else
            __active_result_23166_in_alt_23176 = glam_release!(__active_result_23166_in_alt_23176, glam_args)
        end
        __active_23161_in_alt_23184 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_23161_in_alt_23184, rank, ) = kernel_00338fba04ce4ac7bad337140bdfe8c8(__active_23161_in_dense_23179, rank, __active_23161_in_alt_23184)
        __active_23161_in_dense_23179 = glam_release!(__active_23161_in_dense_23179, glam_args)
        if __active_23161_in_alt_23184[]
            __active_23161_in_alt_23184 = glam_release!(__active_23161_in_alt_23184, glam_args)
        else
            __active_23161_in_alt_23184 = glam_release!(__active_23161_in_alt_23184, glam_args)
        end
        break
    end
    _condition_23159 = glam_release!(_condition_23159, glam_args)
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
