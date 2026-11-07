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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#20701 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#20701, G, damping, max_iter, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_8627c9123e8242888f58431fc87b2fd8(v0,v1,v2,v3,v4)
        v4[] := finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 1
# arguments: degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #degree#20698 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#20699 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20707 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#20707, #degree#20698, #rank#20699, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_f1631780b5204a94bc3a214f4611e65d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16,v17)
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
# arguments: #rank#20699 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#20698 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#20716 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #degree#20698, #init_arg#20716, #rank#20699, #weight_prev#20708, G, degree, iter, max_iter, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_f461c8db04174295bf307c1f77e8f6a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#20699 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#20698 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#20700 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#20707 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#20715 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#20709, #condition#20707, #degree#20698, #init_arg#20715, #new_rank#20700, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_93ab1c96b8c042f6ba02afa430dea3c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v25,v26)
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
# arguments: #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#20707 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#20698 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#20700 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#20718 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#20709, #condition#20707, #degree#20698, #init_arg#20718, #new_rank#20700, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_4330c01f5ce446e18b7e221c79eea87f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := finch_size(v0,0)
        return v1,v2,v3,v14,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 5
# arguments: #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #condition#20707 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#20698 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#20700 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#20726 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #condition#20707, #degree#20698, #init_arg#20726, #new_rank#20700, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_e473a5c1970241bebd01ce2767358602(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := true
        v15[] := finch_size(v0,0)
        return v1,v14,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 6
# arguments: ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#20707 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#20698 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#20700 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #condition#20707, #degree#20698, #new_rank#20700, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_d859a0aba0a1417784041c7f15c05909(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v15,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 7
# arguments: #new_rank#20700 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#20698 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#20711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#20712 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#20707 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #condition#20707, #new_rank#20700, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_03247cb6d8d54a82add991e7427a6d53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v25,v26,v28,v33,v34,v36)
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
# arguments: #new_rank#20700 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_f9e24ff4c9454f8bbff6f243ee1a50e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v29 = 1:v17
            v16[v29] := (v0[v29] / v1[v29])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 9
# arguments: #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#20709_nnz#20730 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20709_use_dense#20728 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20709_to_sparse#20729 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_alt#20725, ##active#20709_to_sparse#20729, ##active#20709_use_dense#20728, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_e1d20587ae7141adbfdeb9e74fe4cfa4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v28)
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
# arguments: #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#20709_use_dense#20728 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#20709_alt#20725, ##active#20709_use_dense#20728, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_bfb2e54e42c74394859a42b6938f1a34(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#20709_alt#20725, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_d8a3dc3cad3445429114ed326776fab5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##active#20709_stored#20731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20709_use_dense#20728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_alt#20725, ##active#20709_use_dense#20728, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_bb5294e66ecc495e83fcc8a97ea90b45(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 13
# arguments: ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_use_dense#20728 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#20709_alt#20725, ##active#20709_use_dense#20728, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_68ce63da41a8465e8f0cc73f2e822027(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v27 = 1:v16
            v15[v27] <<Finch.initwrite(false)>>= v0[v27]
        end
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 14
# arguments: ##active#20709_use_dense#20728 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active#20709_use_dense#20728, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_0f20addea36f4f62bc5c2bc713c48ba8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 15
# arguments: #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_18efbc22a0f046c7ad56032759c9c5bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v27 = 1:v16
            if v0[v27]
                v2[v27] := v1[v27]
            end
        end
        return v3,v4,v5,v6,v0,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15,v1
    end
end)

# block kernel 16
# arguments: #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_nnz#20722 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#20714_use_dense#20720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_to_sparse#20721 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_to_sparse#20721, ##active_result#20714_use_dense#20720, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_e7830170ea2b4db68d48a66e9e83efcb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v28)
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
# arguments: #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_use_dense#20720 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_use_dense#20720, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_571c9a6d8ec44736960c90d188815f52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_995e0d8d424241ce88cff22dc0aa09ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##active_result#20714_stored#20723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20714_use_dense#20720 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_use_dense#20720, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_269f7ca3801e4a928c64d8b4c2191a85(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v16,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 20
# arguments: ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_use_dense#20720 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_use_dense#20720, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_25a95297cc724a7497790c288eab96e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v27 = 1:v16
            v15[v27] <<Finch.initwrite(false)>>= v0[v27]
        end
        return v1,v2,v0,v3,v4,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 21
# arguments: ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_e8e297f02ec74ab1a0a68d0c7130b0f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v27 = 1:v16
            if v0[v27]
                v2[v27] := v1[v27]
            end
        end
        return v0,v3,v4,v5,v6,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15,v1
    end
end)

# block kernel 22
# arguments: ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_nnz#20722 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#20714_use_dense#20720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_to_sparse#20721 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_to_sparse#20721, ##active_result#20714_use_dense#20720, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_320b2b1e44cf4a129085e58275d3d270(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v28)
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
# arguments: #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_use_dense#20720 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_use_dense#20720, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_571c9a6d8ec44736960c90d188815f52

# block kernel 24
# arguments: ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_67f8b8d943624ecc8c1ae2e30409cb4f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##active_result#20714_stored#20723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20714_use_dense#20720 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_use_dense#20720, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_269f7ca3801e4a928c64d8b4c2191a85

# block kernel 26
# arguments: ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_use_dense#20720 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_use_dense#20720, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_25a95297cc724a7497790c288eab96e8

# block kernel 27
# arguments: ##active_result#20714_use_dense#20720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, ##active_result#20714_use_dense#20720, #active#20709, #active_result#20714, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_41a898f5ebfc435282a16d6f06b1b674(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v16,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 28
# arguments: #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#20711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#20712 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #new_rank_merged#20712, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_ec8c678ddc1a421684505dd872bf9f99(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#20711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#20712 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #new_rank_merged#20712, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_1f55f12dc4ee4e8f90ad638e171866e6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: #new_rank_merged#20712 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20709_alt#20725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20714_alt#20717 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20709 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#20708 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20710 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#20700 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#20707 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_alt#20725, ##active#20709_in_dense#20727, ##active_result#20714_alt#20717, ##active_result#20714_in_dense#20719, #active#20709, #active_result#20714, #condition#20707, #new_rank#20700, #new_rank_last#20710, #weight_prev#20708, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_8fb60ef8a33146c7b5cf9c87a993572d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v30)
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
# arguments: ##active_result#20714_in_dense#20719 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20714_in_alt#20724 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_in_dense#20727, ##active_result#20714_in_alt#20724, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fa61478eaf214a1a8fb6a2763c319ab0(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 32
# arguments: ##active#20709_in_dense#20727 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20709_in_alt#20732 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20709_in_alt#20732, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bf4162b5428640489ec42e8d39e757db(v0,v1,v2)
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
    local _init_arg_20701, rank, degree, _degree_20698, teleport, _rank_20699, rank_diff, iter, _condition_20707, weight, _weight_prev_20708, _init_arg_20716, _active_20709, new_rank, _new_rank_20700, _init_arg_20715, _new_rank_last_20710, _active_result_20714, _init_arg_20718, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _init_arg_20726, __active_20709_alt_20725, __active_20709_in_dense_20727, _new_rank_new_20711, _new_rank_merged_20712, __active_20709_nnz_20730, __active_20709_use_dense_20728, __active_20709_to_sparse_20729, __active_20709_stored_20731, __active_result_20714_nnz_20722, __active_result_20714_use_dense_20720, __active_result_20714_to_sparse_20721, __active_result_20714_stored_20723, __active_result_20714_in_alt_20724, __active_20709_in_alt_20732
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_20701 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_20701, G, damping, max_iter, tolerance, ) = kernel_8627c9123e8242888f58431fc87b2fd8(G, damping, max_iter, tolerance, _init_arg_20701)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_20701[]))), Int(_init_arg_20701[])))
    _init_arg_20701 = glam_release!(_init_arg_20701, glam_args)
    degree = glam_outdegree(G)
    _degree_20698 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(degree, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_20699 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_20707 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_20707, _degree_20698, _rank_20699, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_f1631780b5204a94bc3a214f4611e65d(degree, damping, G, rank, max_iter, tolerance, _degree_20698, teleport, _rank_20699, rank_diff, iter, _condition_20707, finch_size(degree, 0), finch_size(rank, 0), finch_size(_degree_20698, 0), finch_size(_rank_20699, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_20707[]
        _condition_20707 = glam_release!(_condition_20707, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_20699, 0), ))
        _weight_prev_20708 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_20699, 0), ))
        _init_arg_20716 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_degree_20698, _init_arg_20716, _rank_20699, _weight_prev_20708, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_f461c8db04174295bf307c1f77e8f6a2(_rank_20699, _degree_20698, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_20708, _init_arg_20716, finch_size(_rank_20699, 0), finch_size(weight, 0))
        rank = glam_release!(rank, glam_args)
        _active_20709 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_20716[]))), Int(_init_arg_20716[])))
        _init_arg_20716 = glam_release!(_init_arg_20716, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_20700 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_20707 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_20715 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_20709, _condition_20707, _degree_20698, _init_arg_20715, _new_rank_20700, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_93ab1c96b8c042f6ba02afa430dea3c4(G, weight, teleport, _rank_20699, iter, max_iter, tolerance, _active_20709, _degree_20698, _weight_prev_20708, degree, new_rank, _new_rank_20700, rank_diff, rank, _condition_20707, _init_arg_20715, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_20699, 0), finch_size(new_rank, 0), finch_size(_new_rank_20700, 0))
        _rank_20699 = glam_release!(_rank_20699, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_20714 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_20715[]))), Int(_init_arg_20715[])))
        _init_arg_20715 = glam_release!(_init_arg_20715, glam_args)
        _init_arg_20718 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_20709, _condition_20707, _degree_20698, _init_arg_20718, _new_rank_20700, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_4330c01f5ce446e18b7e221c79eea87f(_active_result_20714, _active_20709, _condition_20707, _degree_20698, _new_rank_20700, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, _init_arg_20718)
        _active_result_20714 = glam_release!(_active_result_20714, glam_args)
        __active_result_20714_alt_20717 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_20718[]))), Int(_init_arg_20718[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_20718[])), Finch.PlusOneVector(Int64[])))
        _init_arg_20718 = glam_release!(_init_arg_20718, glam_args)
        __active_result_20714_in_dense_20719 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_20726 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _condition_20707, _degree_20698, _init_arg_20726, _new_rank_20700, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_e473a5c1970241bebd01ce2767358602(_active_20709, __active_result_20714_alt_20717, _condition_20707, _degree_20698, _new_rank_20700, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_20714_in_dense_20719, _init_arg_20726)
        _active_20709 = glam_release!(_active_20709, glam_args)
        __active_20709_alt_20725 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_20726[]))), Int(_init_arg_20726[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_20726[])), Finch.PlusOneVector(Int64[])))
        _init_arg_20726 = glam_release!(_init_arg_20726, glam_args)
        __active_20709_in_dense_20727 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _condition_20707, _degree_20698, _new_rank_20700, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_d859a0aba0a1417784041c7f15c05909(__active_20709_alt_20725, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _condition_20707, _degree_20698, _new_rank_20700, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, __active_20709_in_dense_20727)
        while _condition_20707[]
            _condition_20707 = glam_release!(_condition_20707, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_20700, 0), ))
            _active_20709 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_new_rank_20700, 0), ))
            _active_result_20714 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_new_rank_20700, 0), ))
            _new_rank_new_20711 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_20700, 0), ))
            _new_rank_merged_20712 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_20700, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_20707 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_20710, glam_args)
            (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _condition_20707, _new_rank_20700, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_03247cb6d8d54a82add991e7427a6d53(_new_rank_20700, _degree_20698, _weight_prev_20708, G, _new_rank_last_20710, teleport, rank, iter, max_iter, tolerance, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, degree, weight, _active_20709, _active_result_20714, _new_rank_new_20711, _new_rank_merged_20712, rank_diff, _condition_20707, finch_size(_new_rank_20700, 0), finch_size(_weight_prev_20708, 0), finch_size(G, 0), finch_size(G, 1), finch_size(rank, 0), finch_size(_active_20709, 0), finch_size(_active_result_20714, 0), finch_size(_new_rank_merged_20712, 0))
            _degree_20698 = glam_release!(_degree_20698, glam_args)
            _new_rank_new_20711 = glam_release!(_new_rank_new_20711, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
            weight = glam_release!(weight, glam_args)
            while _condition_20707[]
                _condition_20707 = glam_release!(_condition_20707, glam_args)
                weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_20700, 0), ))
                (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_f9e24ff4c9454f8bbff6f243ee1a50e9(_new_rank_20700, degree, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, iter, max_iter, rank, teleport, tolerance, weight, finch_size(_new_rank_20700, 0))
                _new_rank_20700 = glam_release!(_new_rank_20700, glam_args)
                if __active_20709_in_dense_20727[]
                    __active_20709_in_dense_20727 = glam_release!(__active_20709_in_dense_20727, glam_args)
                    _active_20709 = glam_release!(_active_20709, glam_args)
                    _active_20709 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_weight_prev_20708, 0), ))
                    __active_20709_nnz_20730 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_20709_use_dense_20728 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_20709_to_sparse_20729 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_20709_alt_20725, __active_20709_to_sparse_20729, __active_20709_use_dense_20728, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e1d20587ae7141adbfdeb9e74fe4cfa4(_weight_prev_20708, weight, __active_20709_alt_20725, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_result_20714, _new_rank_last_20710, G, degree, iter, max_iter, rank, teleport, tolerance, _active_20709, __active_20709_nnz_20730, __active_20709_use_dense_20728, __active_20709_to_sparse_20729, finch_size(_weight_prev_20708, 0), finch_size(_active_20709, 0))
                    __active_20709_nnz_20730 = glam_release!(__active_20709_nnz_20730, glam_args)
                    if __active_20709_to_sparse_20729[]
                        __active_20709_to_sparse_20729 = glam_release!(__active_20709_to_sparse_20729, glam_args)
                        __active_20709_alt_20725 = glam_release!(__active_20709_alt_20725, glam_args)
                        __active_20709_alt_20725 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_20709, 0), ))
                        (__active_20709_alt_20725, __active_20709_use_dense_20728, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_bfb2e54e42c74394859a42b6938f1a34(_active_20709, __active_20709_use_dense_20728, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_20709_alt_20725, finch_size(_active_20709, 0))
                    else
                        __active_20709_to_sparse_20729 = glam_release!(__active_20709_to_sparse_20729, glam_args)
                    end
                else
                    __active_20709_in_dense_20727 = glam_release!(__active_20709_in_dense_20727, glam_args)
                    __active_20709_alt_20725 = glam_release!(__active_20709_alt_20725, glam_args)
                    __active_20709_alt_20725 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_20708, 0), ))
                    (__active_20709_alt_20725, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d8a3dc3cad3445429114ed326776fab5(_weight_prev_20708, weight, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, G, degree, iter, max_iter, rank, teleport, tolerance, __active_20709_alt_20725, finch_size(_weight_prev_20708, 0))
                    __active_20709_stored_20731 = glam_dimension_size(__active_20709_alt_20725, 0)
                    __active_20709_use_dense_20728 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_20709_alt_20725, __active_20709_use_dense_20728, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_bb5294e66ecc495e83fcc8a97ea90b45(__active_20709_stored_20731, __active_20709_alt_20725, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_20709_use_dense_20728)
                    __active_20709_stored_20731 = glam_release!(__active_20709_stored_20731, glam_args)
                    if __active_20709_use_dense_20728[]
                        _active_20709 = glam_release!(_active_20709, glam_args)
                        _active_20709 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_20709_alt_20725, 0), ))
                        (__active_20709_alt_20725, __active_20709_use_dense_20728, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_68ce63da41a8465e8f0cc73f2e822027(__active_20709_alt_20725, __active_20709_use_dense_20728, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_20709, finch_size(__active_20709_alt_20725, 0))
                    end
                end
                __active_20709_in_dense_20727 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_20709_use_dense_20728, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_0f20addea36f4f62bc5c2bc713c48ba8(__active_20709_use_dense_20728, __active_20709_alt_20725, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_20709_in_dense_20727)
                if __active_20709_use_dense_20728[]
                    __active_20709_use_dense_20728 = glam_release!(__active_20709_use_dense_20728, glam_args)
                    (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_18efbc22a0f046c7ad56032759c9c5bb(_active_20709, weight, _weight_prev_20708, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_result_20714, _new_rank_last_20710, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_20709, 0))
                    if __active_result_20714_in_dense_20719[]
                        __active_result_20714_in_dense_20719 = glam_release!(__active_result_20714_in_dense_20719, glam_args)
                        _active_result_20714 = glam_release!(_active_result_20714, glam_args)
                        _active_result_20714 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        __active_result_20714_nnz_20722 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_20714_use_dense_20720 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_20714_to_sparse_20721 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_to_sparse_20721, __active_result_20714_use_dense_20720, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e7830170ea2b4db68d48a66e9e83efcb(_active_20709, G, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, _new_rank_last_20710, _weight_prev_20708, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20714, __active_result_20714_nnz_20722, __active_result_20714_use_dense_20720, __active_result_20714_to_sparse_20721, finch_size(_active_20709, 0), finch_size(G, 1), finch_size(_active_result_20714, 0))
                        __active_result_20714_nnz_20722 = glam_release!(__active_result_20714_nnz_20722, glam_args)
                        if __active_result_20714_to_sparse_20721[]
                            __active_result_20714_to_sparse_20721 = glam_release!(__active_result_20714_to_sparse_20721, glam_args)
                            __active_result_20714_alt_20717 = glam_release!(__active_result_20714_alt_20717, glam_args)
                            __active_result_20714_alt_20717 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_20714, 0), ))
                            (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_use_dense_20720, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_571c9a6d8ec44736960c90d188815f52(_active_result_20714, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_use_dense_20720, _active_20709, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20714_alt_20717, finch_size(_active_result_20714, 0))
                        else
                            __active_result_20714_to_sparse_20721 = glam_release!(__active_result_20714_to_sparse_20721, glam_args)
                        end
                    else
                        __active_result_20714_in_dense_20719 = glam_release!(__active_result_20714_in_dense_20719, glam_args)
                        __active_result_20714_alt_20717 = glam_release!(__active_result_20714_alt_20717, glam_args)
                        __active_result_20714_alt_20717 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_995e0d8d424241ce88cff22dc0aa09ff(_active_20709, G, __active_20709_alt_20725, __active_20709_in_dense_20727, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20714_alt_20717, finch_size(_active_20709, 0), finch_size(G, 1))
                        __active_result_20714_stored_20723 = glam_dimension_size(__active_result_20714_alt_20717, 0)
                        __active_result_20714_use_dense_20720 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_use_dense_20720, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_269f7ca3801e4a928c64d8b4c2191a85(__active_result_20714_stored_20723, __active_result_20714_alt_20717, __active_20709_alt_20725, __active_20709_in_dense_20727, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20714_use_dense_20720)
                        __active_result_20714_stored_20723 = glam_release!(__active_result_20714_stored_20723, glam_args)
                        if __active_result_20714_use_dense_20720[]
                            _active_result_20714 = glam_release!(_active_result_20714, glam_args)
                            _active_result_20714 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_20714_alt_20717, 0), ))
                            (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_use_dense_20720, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25a95297cc724a7497790c288eab96e8(__active_result_20714_alt_20717, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_use_dense_20720, _active_20709, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20714, finch_size(__active_result_20714_alt_20717, 0))
                        end
                    end
                else
                    __active_20709_use_dense_20728 = glam_release!(__active_20709_use_dense_20728, glam_args)
                    (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e8e297f02ec74ab1a0a68d0c7130b0f4(__active_20709_alt_20725, weight, _weight_prev_20708, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_last_20710, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_20709_alt_20725, 0))
                    if __active_result_20714_in_dense_20719[]
                        __active_result_20714_in_dense_20719 = glam_release!(__active_result_20714_in_dense_20719, glam_args)
                        _active_result_20714 = glam_release!(_active_result_20714, glam_args)
                        _active_result_20714 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        __active_result_20714_nnz_20722 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_20714_use_dense_20720 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_20714_to_sparse_20721 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_to_sparse_20721, __active_result_20714_use_dense_20720, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_320b2b1e44cf4a129085e58275d3d270(__active_20709_alt_20725, G, __active_20709_in_dense_20727, __active_result_20714_alt_20717, _active_20709, _new_rank_last_20710, _weight_prev_20708, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20714, __active_result_20714_nnz_20722, __active_result_20714_use_dense_20720, __active_result_20714_to_sparse_20721, finch_size(__active_20709_alt_20725, 0), finch_size(G, 1), finch_size(_active_result_20714, 0))
                        __active_result_20714_nnz_20722 = glam_release!(__active_result_20714_nnz_20722, glam_args)
                        if __active_result_20714_to_sparse_20721[]
                            __active_result_20714_to_sparse_20721 = glam_release!(__active_result_20714_to_sparse_20721, glam_args)
                            __active_result_20714_alt_20717 = glam_release!(__active_result_20714_alt_20717, glam_args)
                            __active_result_20714_alt_20717 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_20714, 0), ))
                            (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_use_dense_20720, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_571c9a6d8ec44736960c90d188815f52(_active_result_20714, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_use_dense_20720, _active_20709, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20714_alt_20717, finch_size(_active_result_20714, 0))
                        else
                            __active_result_20714_to_sparse_20721 = glam_release!(__active_result_20714_to_sparse_20721, glam_args)
                        end
                    else
                        __active_result_20714_in_dense_20719 = glam_release!(__active_result_20714_in_dense_20719, glam_args)
                        __active_result_20714_alt_20717 = glam_release!(__active_result_20714_alt_20717, glam_args)
                        __active_result_20714_alt_20717 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_67f8b8d943624ecc8c1ae2e30409cb4f(__active_20709_alt_20725, G, __active_20709_in_dense_20727, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20714_alt_20717, finch_size(__active_20709_alt_20725, 0), finch_size(G, 1))
                        __active_result_20714_stored_20723 = glam_dimension_size(__active_result_20714_alt_20717, 0)
                        __active_result_20714_use_dense_20720 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_use_dense_20720, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_269f7ca3801e4a928c64d8b4c2191a85(__active_result_20714_stored_20723, __active_result_20714_alt_20717, __active_20709_alt_20725, __active_20709_in_dense_20727, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20714_use_dense_20720)
                        __active_result_20714_stored_20723 = glam_release!(__active_result_20714_stored_20723, glam_args)
                        if __active_result_20714_use_dense_20720[]
                            _active_result_20714 = glam_release!(_active_result_20714, glam_args)
                            _active_result_20714 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_20714_alt_20717, 0), ))
                            (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_use_dense_20720, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25a95297cc724a7497790c288eab96e8(__active_result_20714_alt_20717, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_use_dense_20720, _active_20709, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20714, finch_size(__active_result_20714_alt_20717, 0))
                        end
                    end
                end
                __active_result_20714_in_dense_20719 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, __active_result_20714_use_dense_20720, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_41a898f5ebfc435282a16d6f06b1b674(__active_result_20714_use_dense_20720, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, _active_20709, _active_result_20714, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20714_in_dense_20719)
                if __active_result_20714_use_dense_20720[]
                    __active_result_20714_use_dense_20720 = glam_release!(__active_result_20714_use_dense_20720, glam_args)
                    _new_rank_new_20711 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_20714, 0), ))
                    _new_rank_merged_20712 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_20714, 0), ))
                    (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_merged_20712, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_ec8c678ddc1a421684505dd872bf9f99(_active_result_20714, G, weight, _new_rank_last_20710, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _weight_prev_20708, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_20711, _new_rank_merged_20712, finch_size(_active_result_20714, 0), finch_size(G, 0))
                    _new_rank_last_20710 = glam_release!(_new_rank_last_20710, glam_args)
                    _new_rank_new_20711 = glam_release!(_new_rank_new_20711, glam_args)
                    weight = glam_release!(weight, glam_args)
                else
                    __active_result_20714_use_dense_20720 = glam_release!(__active_result_20714_use_dense_20720, glam_args)
                    _new_rank_new_20711 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_20714_alt_20717, 0), ))
                    _new_rank_merged_20712 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_20714_alt_20717, 0), ))
                    (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _new_rank_merged_20712, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_1f55f12dc4ee4e8f90ad638e171866e6(__active_result_20714_alt_20717, G, weight, _new_rank_last_20710, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _weight_prev_20708, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_20711, _new_rank_merged_20712, finch_size(__active_result_20714_alt_20717, 0), finch_size(G, 0))
                    _new_rank_last_20710 = glam_release!(_new_rank_last_20710, glam_args)
                    _new_rank_new_20711 = glam_release!(_new_rank_new_20711, glam_args)
                    weight = glam_release!(weight, glam_args)
                end
                _new_rank_last_20710 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_20712, 0), ))
                _new_rank_20700 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_20712, 0), ))
                rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _condition_20707 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _condition_20707, _new_rank_20700, _new_rank_last_20710, _weight_prev_20708, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_8fb60ef8a33146c7b5cf9c87a993572d(_new_rank_merged_20712, teleport, rank, iter, max_iter, tolerance, __active_20709_alt_20725, __active_20709_in_dense_20727, __active_result_20714_alt_20717, __active_result_20714_in_dense_20719, _active_20709, _active_result_20714, _weight_prev_20708, G, degree, _new_rank_last_20710, _new_rank_20700, rank_diff, _condition_20707, finch_size(_new_rank_merged_20712, 0), finch_size(rank, 0), finch_size(_new_rank_20700, 0))
                _new_rank_merged_20712 = glam_release!(_new_rank_merged_20712, glam_args)
                rank_diff = glam_release!(rank_diff, glam_args)
            end
            _condition_20707 = glam_release!(_condition_20707, glam_args)
            break
        end
        _condition_20707 = glam_release!(_condition_20707, glam_args)
        __active_result_20714_in_alt_20724 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_20709_in_dense_20727, __active_result_20714_in_alt_20724, rank, ) = kernel_fa61478eaf214a1a8fb6a2763c319ab0(__active_result_20714_in_dense_20719, __active_20709_in_dense_20727, rank, __active_result_20714_in_alt_20724)
        __active_20709_alt_20725 = glam_release!(__active_20709_alt_20725, glam_args)
        __active_result_20714_alt_20717 = glam_release!(__active_result_20714_alt_20717, glam_args)
        __active_result_20714_in_dense_20719 = glam_release!(__active_result_20714_in_dense_20719, glam_args)
        _active_20709 = glam_release!(_active_20709, glam_args)
        _active_result_20714 = glam_release!(_active_result_20714, glam_args)
        _degree_20698 = glam_release!(_degree_20698, glam_args)
        _new_rank_20700 = glam_release!(_new_rank_20700, glam_args)
        _new_rank_last_20710 = glam_release!(_new_rank_last_20710, glam_args)
        _weight_prev_20708 = glam_release!(_weight_prev_20708, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_20714_in_alt_20724[]
            __active_result_20714_in_alt_20724 = glam_release!(__active_result_20714_in_alt_20724, glam_args)
        else
            __active_result_20714_in_alt_20724 = glam_release!(__active_result_20714_in_alt_20724, glam_args)
        end
        __active_20709_in_alt_20732 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_20709_in_alt_20732, rank, ) = kernel_bf4162b5428640489ec42e8d39e757db(__active_20709_in_dense_20727, rank, __active_20709_in_alt_20732)
        __active_20709_in_dense_20727 = glam_release!(__active_20709_in_dense_20727, glam_args)
        if __active_20709_in_alt_20732[]
            __active_20709_in_alt_20732 = glam_release!(__active_20709_in_alt_20732, glam_args)
        else
            __active_20709_in_alt_20732 = glam_release!(__active_20709_in_alt_20732, glam_args)
        end
        break
    end
    _condition_20707 = glam_release!(_condition_20707, glam_args)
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
