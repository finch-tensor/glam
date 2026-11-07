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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#22133 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#22133, G, damping, max_iter, tolerance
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
# arguments: degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #degree#22130 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#22131 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22139, #degree#22130, #rank#22131, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #rank#22131 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#22130 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#22148 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #degree#22130, #init_arg#22148, #rank#22131, #weight_prev#22140, G, degree, iter, max_iter, teleport, tolerance, weight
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#22131 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#22130 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#22139 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22147 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#22141, #condition#22139, #degree#22130, #init_arg#22147, #new_rank#22132, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#22139 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#22130 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#22150 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#22141, #condition#22139, #degree#22130, #init_arg#22150, #new_rank#22132, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #condition#22139 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#22130 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22158 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #condition#22139, #degree#22130, #init_arg#22158, #new_rank#22132, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#22139 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#22130 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #condition#22139, #degree#22130, #new_rank#22132, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #new_rank#22132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#22130 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#22143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#22144 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#22139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #active#22141, #active_result#22146, #condition#22139, #new_rank#22132, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #new_rank#22132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_9a928cd1e345460e9b3fd840bd5f8e73(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        for v39 = 1:v25
            v24[v39] := (v0[v39] / v1[v39])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v1,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 9
# arguments: #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#22141_nnz#22162 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22141_use_dense#22160 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22141_to_sparse#22161 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_to_sparse#22161, ##active#22141_use_dense#22160, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_b811ea968d924a84b6e10b3edb13d35b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v38)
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
# arguments: #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_use_dense#22160 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_use_dense#22160, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_a259675ac1744930870dda9d0978eae2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_e99fcb9d7fed4bd685158850a86e8212(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##active#22141_stored#22163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#22141_use_dense#22160 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_use_dense#22160, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_14c5b5ce10ac4ba9a6e49b458174ea27(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v1,v24,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 13
# arguments: ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_use_dense#22160 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_use_dense#22160, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_ffb2f81f97b54f14b3b1dd978be01441(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23 .= false
        for v37 = 1:v24
            v23[v37] <<Finch.initwrite(false)>>= v0[v37]
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v23,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 14
# arguments: ##active#22141_use_dense#22160 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active#22141_use_dense#22160, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_7b2fc93c2bc440c89d31ee55c0c25e2a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v24,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 15
# arguments: #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_415ae5426e644ebcb50911f463aa29f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        for v37 = 1:v24
            if v0[v37]
                v2[v37] := v1[v37]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v2,v17,v18,v19,v20,v21,v22,v23,v1
    end
end)

# block kernel 16
# arguments: #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#22168 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22169 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22170 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, #G_T#22165, #G_stored#22167, #active#22141, #new_rank_last#22142, #push_pull_condition#22170, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_5ce35a8b725a45bf971b12e2fc386fd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := (max(finch_size(v0,0),1) * max(min(finch_size(v1,0),v2[]),1))
        v23[] := (max(min(finch_size(v1,0),finch_size(v3,0)),1) * max(v4[],1))
        v24[] := (v22[] <= v23[])
        return v2,v5,v6,v7,v8,v9,v10,v11,v12,v0,v4,v1,v13,v24,v14,v3,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 17
# arguments: #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#23288 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_26b77798c0f242dc8927486eb5ea23fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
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
# arguments: #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_20243b9560f346d4b7e898db2fce2888(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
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
# arguments: #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_nnz#22154 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#22146_use_dense#22152 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_to_sparse#22153 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_to_sparse#22153, ##active_result#22146_use_dense#22152, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_33089cdf7efc4b848c905143e8e476cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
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
# arguments: #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_use_dense#22152 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_use_dense#22152, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_bae8baa6262a4d889f47fc2bb258e26f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#22174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22175 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22176 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #push_pull_condition#22176, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_552abd437d04468ea978984653acdd66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := (max(finch_size(v0,0),1) * max(min(finch_size(v1,0),v2[]),1))
        v23[] := (max(min(finch_size(v1,0),finch_size(v3,0)),1) * max(v4[],1))
        v24[] := (v22[] <= v23[])
        return v5,v2,v6,v7,v8,v9,v10,v11,v0,v4,v1,v12,v13,v24,v14,v3,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 22
# arguments: #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#23541 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_d9112a9d37a64aceb3500fdf16b9362d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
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
# arguments: #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_ecb8affd10b747cc97f8025a9003a961(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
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
# arguments: ##active_result#22146_stored#22155 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_use_dense#22152 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_use_dense#22152, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_5148be0344724cac966ac3f565202ac7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v24,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 25
# arguments: ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_use_dense#22152 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_use_dense#22152, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_bff87d0ec1994c45900acf4e9c27dd99(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23 .= false
        for v37 = 1:v24
            v23[v37] <<Finch.initwrite(false)>>= v0[v37]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v23,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 26
# arguments: ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_9873679157e34ca18cf0a04d6348fd85(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        for v37 = 1:v24
            if v0[v37]
                v2[v37] := v1[v37]
            end
        end
        return v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15,v16,v2,v17,v18,v19,v20,v21,v22,v23,v1
    end
end)

# block kernel 27
# arguments: #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###active#22141_alt#22157_stored#22178 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#22181 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22183 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, #G_T#22165, #G_stored#22167, #active#22141, #new_rank_last#22142, #push_pull_condition#22183, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_d2340f8b7f63435fb05815c95e98aca5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23[] := (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v24[] := (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v25[] := (v23[] <= v24[])
        return v5,v6,v2,v7,v8,v9,v10,v11,v12,v0,v4,v13,v14,v25,v15,v3,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 28
# arguments: ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#23855 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_05724b18441f402eb2ce71819c95bd99(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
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
# arguments: ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_aa844757667a4c409a9186cd7dbe8233(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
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
# arguments: #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_nnz#22154 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#22146_use_dense#22152 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_to_sparse#22153 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_to_sparse#22153, ##active_result#22146_use_dense#22152, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_33089cdf7efc4b848c905143e8e476cf

# block kernel 31
# arguments: #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_use_dense#22152 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_use_dense#22152, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_bae8baa6262a4d889f47fc2bb258e26f

# block kernel 32
# arguments: #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###active#22141_alt#22157_stored#22185 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#22188 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22189 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22190 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #push_pull_condition#22190, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_bd684e8b558441659e41b1e181ae715c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23[] := (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v24[] := (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v25[] := (v23[] <= v24[])
        return v5,v6,v7,v2,v8,v9,v10,v11,v0,v4,v12,v13,v14,v25,v15,v3,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 33
# arguments: ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#24172 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_7f84c8af587b443587936732cb63ec1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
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
# arguments: ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_b8685943c23d40dab2814739b4655141(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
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
# arguments: ##active_result#22146_stored#22155 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_use_dense#22152 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_use_dense#22152, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_5148be0344724cac966ac3f565202ac7

# block kernel 36
# arguments: ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_use_dense#22152 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_use_dense#22152, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_bff87d0ec1994c45900acf4e9c27dd99

# block kernel 37
# arguments: ##active_result#22146_use_dense#22152 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, ##active_result#22146_use_dense#22152, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_e7254ef8af7d4007b68e492ef4406a33(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v24,v0,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 38
# arguments: #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22195 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22196 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #push_pull_condition#22196, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_99e216efdcc149debc750b0db4a11541(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v25[] := (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(finch_size(v0,0),v5[]),1))
        v26[] := (v24[] <= v25[])
        return v6,v7,v8,v9,v2,v10,v11,v12,v13,v14,v1,v5,v15,v0,v16,v26,v17,v4,v18,v19,v20,v21,v22,v23,v3
    end
end)

# block kernel 39
# arguments: #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#22143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#24561 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #new_rank_new#22143, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_4dbe0d7cb66a483d85f2c21db8e2b5a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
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
# arguments: #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#22143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #new_rank_new#22143, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_102dd6ac4cec46a2a3048768db68420e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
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
# arguments: #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#22143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#22144 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_merged#22144, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_a8641681d2d94986bc3f316ed2f25f8c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        for v39 = 1:v25
            v24[v39] := ifelse(v0[v39],v1[v39],v2[v39])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v24,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 42
# arguments: ###active_result#22146_alt#22149_stored#22198 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22203 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #push_pull_condition#22203, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_d0348af7dcac43759cf67201c97afd3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v25[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v26[] := (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(v0[],v5[]),1))
        v27[] := (v25[] <= v26[])
        return v6,v7,v8,v9,v10,v2,v11,v12,v13,v14,v1,v5,v15,v16,v17,v27,v18,v4,v19,v20,v21,v22,v23,v24,v3
    end
end)

# block kernel 43
# arguments: ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#22143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#24830 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #new_rank_new#22143, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_8403ccdfe0b949179f6a5663f8d89453(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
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
# arguments: ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#22143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_last#22142, #new_rank_new#22143, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_1d02fee1d99b4d35abf105590ebaf56f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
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
# arguments: ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_new#22143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#22144 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #new_rank_merged#22144, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_f21755827a164ad7b632d637f3ed61da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24 .= 0.0
        for v39 = 1:v25
            v24[v39] <<Finch.initwrite(0.0)>>= ifelse(v0[v39],v1[v39],v2[v39])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v24,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 46
# arguments: #new_rank_merged#22144 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22165_stored#22166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22171_stored#22172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22177_stored#22179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22184_stored#22186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22191_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22197_stored#22199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22141_alt#22157 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22146_alt#22149 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22165 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22141 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22146 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#22140 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22142 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#22139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22165_stored#22166, ##G_T#22171_stored#22172, ##G_T#22177_stored#22179, ##G_T#22184_stored#22186, ##G_T#22191_stored#22192, ##G_T#22197_stored#22199, ##active#22141_alt#22157, ##active#22141_in_dense#22159, ##active_result#22146_alt#22149, ##active_result#22146_in_dense#22151, #G_T#22165, #G_stored#22167, #active#22141, #active_result#22146, #condition#22139, #new_rank#22132, #new_rank_last#22142, #weight_prev#22140, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_ceac112b6a3d4d6f994b560d3b20055a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v40)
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
# arguments: ##active_result#22146_in_dense#22151 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22146_in_alt#22156 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22141_in_dense#22159, ##active_result#22146_in_alt#22156, rank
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

# block kernel 48
# arguments: ##active#22141_in_dense#22159 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#22141_in_alt#22164 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22141_in_alt#22164, rank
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
    local _init_arg_22133, rank, degree, _degree_22130, teleport, _rank_22131, rank_diff, iter, _condition_22139, weight, _weight_prev_22140, _init_arg_22148, _active_22141, new_rank, _new_rank_22132, _init_arg_22147, _new_rank_last_22142, _active_result_22146, _init_arg_22150, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _init_arg_22158, __active_22141_alt_22157, __active_22141_in_dense_22159, _new_rank_new_22143, _new_rank_merged_22144, _G_T_22165, _G_stored_22167, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_nnz_22162, __active_22141_use_dense_22160, __active_22141_to_sparse_22161, __active_22141_stored_22163, _push_pull_cost_22168, _push_pull_cost_22169, _push_pull_condition_22170, _short_circuit_23288, __active_result_22146_nnz_22154, __active_result_22146_use_dense_22152, __active_result_22146_to_sparse_22153, _push_pull_cost_22174, _push_pull_cost_22175, _push_pull_condition_22176, _short_circuit_23541, __active_result_22146_stored_22155, ___active_22141_alt_22157_stored_22178, _push_pull_cost_22181, _push_pull_cost_22182, _push_pull_condition_22183, _short_circuit_23855, ___active_22141_alt_22157_stored_22185, _push_pull_cost_22188, _push_pull_cost_22189, _push_pull_condition_22190, _short_circuit_24172, _push_pull_cost_22194, _push_pull_cost_22195, _push_pull_condition_22196, _short_circuit_24561, ___active_result_22146_alt_22149_stored_22198, _push_pull_cost_22201, _push_pull_cost_22202, _push_pull_condition_22203, _short_circuit_24830, __active_result_22146_in_alt_22156, __active_22141_in_alt_22164
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_22133 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_22133, G, damping, max_iter, tolerance, ) = kernel_8627c9123e8242888f58431fc87b2fd8(G, damping, max_iter, tolerance, _init_arg_22133)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_22133[]))), Int(_init_arg_22133[])))
    _init_arg_22133 = glam_release!(_init_arg_22133, glam_args)
    degree = glam_outdegree(G)
    _degree_22130 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(degree, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_22131 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_22139 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_22139, _degree_22130, _rank_22131, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_f1631780b5204a94bc3a214f4611e65d(degree, damping, G, rank, max_iter, tolerance, _degree_22130, teleport, _rank_22131, rank_diff, iter, _condition_22139, finch_size(degree, 0), finch_size(rank, 0), finch_size(_degree_22130, 0), finch_size(_rank_22131, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_22139[]
        _condition_22139 = glam_release!(_condition_22139, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_22131, 0), ))
        _weight_prev_22140 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_22131, 0), ))
        _init_arg_22148 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_degree_22130, _init_arg_22148, _rank_22131, _weight_prev_22140, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_f461c8db04174295bf307c1f77e8f6a2(_rank_22131, _degree_22130, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_22140, _init_arg_22148, finch_size(_rank_22131, 0), finch_size(weight, 0))
        rank = glam_release!(rank, glam_args)
        _active_22141 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22148[]))), Int(_init_arg_22148[])))
        _init_arg_22148 = glam_release!(_init_arg_22148, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_22132 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_22139 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_22147 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_22141, _condition_22139, _degree_22130, _init_arg_22147, _new_rank_22132, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_93ab1c96b8c042f6ba02afa430dea3c4(G, weight, teleport, _rank_22131, iter, max_iter, tolerance, _active_22141, _degree_22130, _weight_prev_22140, degree, new_rank, _new_rank_22132, rank_diff, rank, _condition_22139, _init_arg_22147, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_22131, 0), finch_size(new_rank, 0), finch_size(_new_rank_22132, 0))
        _rank_22131 = glam_release!(_rank_22131, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_22146 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22147[]))), Int(_init_arg_22147[])))
        _init_arg_22147 = glam_release!(_init_arg_22147, glam_args)
        _init_arg_22150 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_22141, _condition_22139, _degree_22130, _init_arg_22150, _new_rank_22132, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_4330c01f5ce446e18b7e221c79eea87f(_active_result_22146, _active_22141, _condition_22139, _degree_22130, _new_rank_22132, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, _init_arg_22150)
        _active_result_22146 = glam_release!(_active_result_22146, glam_args)
        __active_result_22146_alt_22149 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22150[]))), Int(_init_arg_22150[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_22150[])), Finch.PlusOneVector(Int64[])))
        _init_arg_22150 = glam_release!(_init_arg_22150, glam_args)
        __active_result_22146_in_dense_22151 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_22158 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _condition_22139, _degree_22130, _init_arg_22158, _new_rank_22132, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_e473a5c1970241bebd01ce2767358602(_active_22141, __active_result_22146_alt_22149, _condition_22139, _degree_22130, _new_rank_22132, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_22146_in_dense_22151, _init_arg_22158)
        _active_22141 = glam_release!(_active_22141, glam_args)
        __active_22141_alt_22157 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22158[]))), Int(_init_arg_22158[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_22158[])), Finch.PlusOneVector(Int64[])))
        _init_arg_22158 = glam_release!(_init_arg_22158, glam_args)
        __active_22141_in_dense_22159 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _condition_22139, _degree_22130, _new_rank_22132, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_d859a0aba0a1417784041c7f15c05909(__active_22141_alt_22157, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _condition_22139, _degree_22130, _new_rank_22132, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, __active_22141_in_dense_22159)
        while _condition_22139[]
            _condition_22139 = glam_release!(_condition_22139, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_22132, 0), ))
            _active_22141 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_new_rank_22132, 0), ))
            _active_result_22146 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_new_rank_22132, 0), ))
            _new_rank_new_22143 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_22132, 0), ))
            _new_rank_merged_22144 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_22132, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_22139 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_22142, glam_args)
            (__active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _active_22141, _active_result_22146, _condition_22139, _new_rank_22132, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_03247cb6d8d54a82add991e7427a6d53(_new_rank_22132, _degree_22130, _weight_prev_22140, G, _new_rank_last_22142, teleport, rank, iter, max_iter, tolerance, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, degree, weight, _active_22141, _active_result_22146, _new_rank_new_22143, _new_rank_merged_22144, rank_diff, _condition_22139, finch_size(_new_rank_22132, 0), finch_size(_weight_prev_22140, 0), finch_size(G, 0), finch_size(G, 1), finch_size(rank, 0), finch_size(_active_22141, 0), finch_size(_active_result_22146, 0), finch_size(_new_rank_merged_22144, 0))
            _degree_22130 = glam_release!(_degree_22130, glam_args)
            _new_rank_new_22143 = glam_release!(_new_rank_new_22143, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
            weight = glam_release!(weight, glam_args)
            _G_T_22165 = glam_transpose(G, (1, 0,))
            _G_stored_22167 = glam_dimension_size(G, 1)
            __G_T_22165_stored_22166 = glam_dimension_size(_G_T_22165, 1)
            __G_T_22171_stored_22172 = glam_dimension_size(_G_T_22165, 1)
            __G_T_22177_stored_22179 = glam_dimension_size(_G_T_22165, 1)
            __G_T_22184_stored_22186 = glam_dimension_size(_G_T_22165, 1)
            __G_T_22191_stored_22192 = glam_dimension_size(_G_T_22165, 1)
            __G_T_22197_stored_22199 = glam_dimension_size(_G_T_22165, 1)
            while _condition_22139[]
                _condition_22139 = glam_release!(_condition_22139, glam_args)
                weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_22132, 0), ))
                (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_9a928cd1e345460e9b3fd840bd5f8e73(_new_rank_22132, degree, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, iter, max_iter, rank, teleport, tolerance, weight, finch_size(_new_rank_22132, 0))
                _new_rank_22132 = glam_release!(_new_rank_22132, glam_args)
                if __active_22141_in_dense_22159[]
                    __active_22141_in_dense_22159 = glam_release!(__active_22141_in_dense_22159, glam_args)
                    _active_22141 = glam_release!(_active_22141, glam_args)
                    _active_22141 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_weight_prev_22140, 0), ))
                    __active_22141_nnz_22162 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_22141_use_dense_22160 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_22141_to_sparse_22161 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_to_sparse_22161, __active_22141_use_dense_22160, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_b811ea968d924a84b6e10b3edb13d35b(_weight_prev_22140, weight, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_result_22146, _new_rank_last_22142, G, degree, iter, max_iter, rank, teleport, tolerance, _active_22141, __active_22141_nnz_22162, __active_22141_use_dense_22160, __active_22141_to_sparse_22161, finch_size(_weight_prev_22140, 0), finch_size(_active_22141, 0))
                    __active_22141_nnz_22162 = glam_release!(__active_22141_nnz_22162, glam_args)
                    if __active_22141_to_sparse_22161[]
                        __active_22141_to_sparse_22161 = glam_release!(__active_22141_to_sparse_22161, glam_args)
                        __active_22141_alt_22157 = glam_release!(__active_22141_alt_22157, glam_args)
                        __active_22141_alt_22157 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_22141, 0), ))
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_use_dense_22160, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a259675ac1744930870dda9d0978eae2(_active_22141, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_use_dense_22160, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_22141_alt_22157, finch_size(_active_22141, 0))
                    else
                        __active_22141_to_sparse_22161 = glam_release!(__active_22141_to_sparse_22161, glam_args)
                    end
                else
                    __active_22141_in_dense_22159 = glam_release!(__active_22141_in_dense_22159, glam_args)
                    __active_22141_alt_22157 = glam_release!(__active_22141_alt_22157, glam_args)
                    __active_22141_alt_22157 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_22140, 0), ))
                    (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e99fcb9d7fed4bd685158850a86e8212(_weight_prev_22140, weight, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, G, degree, iter, max_iter, rank, teleport, tolerance, __active_22141_alt_22157, finch_size(_weight_prev_22140, 0))
                    __active_22141_stored_22163 = glam_dimension_size(__active_22141_alt_22157, 0)
                    __active_22141_use_dense_22160 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_use_dense_22160, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_14c5b5ce10ac4ba9a6e49b458174ea27(__active_22141_stored_22163, __active_22141_alt_22157, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_22141_use_dense_22160)
                    __active_22141_stored_22163 = glam_release!(__active_22141_stored_22163, glam_args)
                    if __active_22141_use_dense_22160[]
                        _active_22141 = glam_release!(_active_22141, glam_args)
                        _active_22141 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_22141_alt_22157, 0), ))
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_use_dense_22160, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ffb2f81f97b54f14b3b1dd978be01441(__active_22141_alt_22157, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_use_dense_22160, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_22141, finch_size(__active_22141_alt_22157, 0))
                    end
                end
                __active_22141_in_dense_22159 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_22141_use_dense_22160, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7b2fc93c2bc440c89d31ee55c0c25e2a(__active_22141_use_dense_22160, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_22141_in_dense_22159)
                if __active_22141_use_dense_22160[]
                    __active_22141_use_dense_22160 = glam_release!(__active_22141_use_dense_22160, glam_args)
                    (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_415ae5426e644ebcb50911f463aa29f6(_active_22141, weight, _weight_prev_22140, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_result_22146, _new_rank_last_22142, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_22141, 0))
                    if __active_result_22146_in_dense_22151[]
                        __active_result_22146_in_dense_22151 = glam_release!(__active_result_22146_in_dense_22151, glam_args)
                        _push_pull_cost_22168 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_cost_22169 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_condition_22170 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _new_rank_last_22142, _push_pull_condition_22170, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5ce35a8b725a45bf971b12e2fc386fd6(_G_T_22165, _active_22141, __G_T_22165_stored_22166, G, _G_stored_22167, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_22168, _push_pull_cost_22169, _push_pull_condition_22170)
                        _active_result_22146 = glam_release!(_active_result_22146, glam_args)
                        _push_pull_cost_22168 = glam_release!(_push_pull_cost_22168, glam_args)
                        _push_pull_cost_22169 = glam_release!(_push_pull_cost_22169, glam_args)
                        if _push_pull_condition_22170[]
                            _push_pull_condition_22170 = glam_release!(_push_pull_condition_22170, glam_args)
                            _active_result_22146 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_22165, 0), ))
                            _short_circuit_23288 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_26b77798c0f242dc8927486eb5ea23fc(_active_22141, _G_T_22165, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_stored_22167, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_22146, _short_circuit_23288, finch_size(_active_22141, 0), finch_size(_G_T_22165, 0))
                            _short_circuit_23288 = glam_release!(_short_circuit_23288, glam_args)
                        else
                            _push_pull_condition_22170 = glam_release!(_push_pull_condition_22170, glam_args)
                            _active_result_22146 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_20243b9560f346d4b7e898db2fce2888(_active_22141, G, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_22146, finch_size(_active_22141, 0), finch_size(G, 1))
                        end
                        __active_result_22146_nnz_22154 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_22146_use_dense_22152 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_22146_to_sparse_22153 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_to_sparse_22153, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_33089cdf7efc4b848c905143e8e476cf(_active_result_22146, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22146_nnz_22154, __active_result_22146_use_dense_22152, __active_result_22146_to_sparse_22153, finch_size(_active_result_22146, 0))
                        __active_result_22146_nnz_22154 = glam_release!(__active_result_22146_nnz_22154, glam_args)
                        if __active_result_22146_to_sparse_22153[]
                            __active_result_22146_to_sparse_22153 = glam_release!(__active_result_22146_to_sparse_22153, glam_args)
                            __active_result_22146_alt_22149 = glam_release!(__active_result_22146_alt_22149, glam_args)
                            __active_result_22146_alt_22149 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_22146, 0), ))
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_bae8baa6262a4d889f47fc2bb258e26f(_active_result_22146, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22146_alt_22149, finch_size(_active_result_22146, 0))
                        else
                            __active_result_22146_to_sparse_22153 = glam_release!(__active_result_22146_to_sparse_22153, glam_args)
                        end
                    else
                        __active_result_22146_in_dense_22151 = glam_release!(__active_result_22146_in_dense_22151, glam_args)
                        _push_pull_cost_22174 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_cost_22175 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_condition_22176 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _push_pull_condition_22176, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_552abd437d04468ea978984653acdd66(_G_T_22165, _active_22141, __G_T_22171_stored_22172, G, _G_stored_22167, __G_T_22165_stored_22166, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_22174, _push_pull_cost_22175, _push_pull_condition_22176)
                        __active_result_22146_alt_22149 = glam_release!(__active_result_22146_alt_22149, glam_args)
                        _push_pull_cost_22174 = glam_release!(_push_pull_cost_22174, glam_args)
                        _push_pull_cost_22175 = glam_release!(_push_pull_cost_22175, glam_args)
                        if _push_pull_condition_22176[]
                            _push_pull_condition_22176 = glam_release!(_push_pull_condition_22176, glam_args)
                            __active_result_22146_alt_22149 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_22165, 0), ))
                            _short_circuit_23541 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d9112a9d37a64aceb3500fdf16b9362d(_active_22141, _G_T_22165, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, _G_stored_22167, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22146_alt_22149, _short_circuit_23541, finch_size(_active_22141, 0), finch_size(_G_T_22165, 0))
                            _short_circuit_23541 = glam_release!(_short_circuit_23541, glam_args)
                        else
                            _push_pull_condition_22176 = glam_release!(_push_pull_condition_22176, glam_args)
                            __active_result_22146_alt_22149 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ecb8affd10b747cc97f8025a9003a961(_active_22141, G, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, _G_T_22165, _G_stored_22167, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22146_alt_22149, finch_size(_active_22141, 0), finch_size(G, 1))
                        end
                        __active_result_22146_stored_22155 = glam_dimension_size(__active_result_22146_alt_22149, 0)
                        __active_result_22146_use_dense_22152 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5148be0344724cac966ac3f565202ac7(__active_result_22146_stored_22155, __active_result_22146_alt_22149, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22146_use_dense_22152)
                        __active_result_22146_stored_22155 = glam_release!(__active_result_22146_stored_22155, glam_args)
                        if __active_result_22146_use_dense_22152[]
                            _active_result_22146 = glam_release!(_active_result_22146, glam_args)
                            _active_result_22146 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_22146_alt_22149, 0), ))
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_bff87d0ec1994c45900acf4e9c27dd99(__active_result_22146_alt_22149, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_22146, finch_size(__active_result_22146_alt_22149, 0))
                        end
                    end
                else
                    __active_22141_use_dense_22160 = glam_release!(__active_22141_use_dense_22160, glam_args)
                    (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_9873679157e34ca18cf0a04d6348fd85(__active_22141_alt_22157, weight, _weight_prev_22140, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_22141_alt_22157, 0))
                    if __active_result_22146_in_dense_22151[]
                        __active_result_22146_in_dense_22151 = glam_release!(__active_result_22146_in_dense_22151, glam_args)
                        ___active_22141_alt_22157_stored_22178 = glam_dimension_size(__active_22141_alt_22157, 0)
                        _active_result_22146 = glam_release!(_active_result_22146, glam_args)
                        _push_pull_cost_22181 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_cost_22182 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_condition_22183 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _new_rank_last_22142, _push_pull_condition_22183, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d2340f8b7f63435fb05815c95e98aca5(_G_T_22165, ___active_22141_alt_22157_stored_22178, __G_T_22177_stored_22179, G, _G_stored_22167, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _active_22141, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_22181, _push_pull_cost_22182, _push_pull_condition_22183)
                        ___active_22141_alt_22157_stored_22178 = glam_release!(___active_22141_alt_22157_stored_22178, glam_args)
                        _push_pull_cost_22181 = glam_release!(_push_pull_cost_22181, glam_args)
                        _push_pull_cost_22182 = glam_release!(_push_pull_cost_22182, glam_args)
                        if _push_pull_condition_22183[]
                            _push_pull_condition_22183 = glam_release!(_push_pull_condition_22183, glam_args)
                            _active_result_22146 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_22165, 0), ))
                            _short_circuit_23855 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_05724b18441f402eb2ce71819c95bd99(__active_22141_alt_22157, _G_T_22165, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_stored_22167, _active_22141, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_22146, _short_circuit_23855, finch_size(__active_22141_alt_22157, 0), finch_size(_G_T_22165, 0))
                            _short_circuit_23855 = glam_release!(_short_circuit_23855, glam_args)
                        else
                            _push_pull_condition_22183 = glam_release!(_push_pull_condition_22183, glam_args)
                            _active_result_22146 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_aa844757667a4c409a9186cd7dbe8233(__active_22141_alt_22157, G, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_22146, finch_size(__active_22141_alt_22157, 0), finch_size(G, 1))
                        end
                        __active_result_22146_nnz_22154 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_22146_use_dense_22152 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_22146_to_sparse_22153 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_to_sparse_22153, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_33089cdf7efc4b848c905143e8e476cf(_active_result_22146, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22146_nnz_22154, __active_result_22146_use_dense_22152, __active_result_22146_to_sparse_22153, finch_size(_active_result_22146, 0))
                        __active_result_22146_nnz_22154 = glam_release!(__active_result_22146_nnz_22154, glam_args)
                        if __active_result_22146_to_sparse_22153[]
                            __active_result_22146_to_sparse_22153 = glam_release!(__active_result_22146_to_sparse_22153, glam_args)
                            __active_result_22146_alt_22149 = glam_release!(__active_result_22146_alt_22149, glam_args)
                            __active_result_22146_alt_22149 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_22146, 0), ))
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_bae8baa6262a4d889f47fc2bb258e26f(_active_result_22146, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22146_alt_22149, finch_size(_active_result_22146, 0))
                        else
                            __active_result_22146_to_sparse_22153 = glam_release!(__active_result_22146_to_sparse_22153, glam_args)
                        end
                    else
                        __active_result_22146_in_dense_22151 = glam_release!(__active_result_22146_in_dense_22151, glam_args)
                        ___active_22141_alt_22157_stored_22185 = glam_dimension_size(__active_22141_alt_22157, 0)
                        __active_result_22146_alt_22149 = glam_release!(__active_result_22146_alt_22149, glam_args)
                        _push_pull_cost_22188 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_cost_22189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_condition_22190 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _push_pull_condition_22190, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_bd684e8b558441659e41b1e181ae715c(_G_T_22165, ___active_22141_alt_22157_stored_22185, __G_T_22184_stored_22186, G, _G_stored_22167, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_22188, _push_pull_cost_22189, _push_pull_condition_22190)
                        ___active_22141_alt_22157_stored_22185 = glam_release!(___active_22141_alt_22157_stored_22185, glam_args)
                        _push_pull_cost_22188 = glam_release!(_push_pull_cost_22188, glam_args)
                        _push_pull_cost_22189 = glam_release!(_push_pull_cost_22189, glam_args)
                        if _push_pull_condition_22190[]
                            _push_pull_condition_22190 = glam_release!(_push_pull_condition_22190, glam_args)
                            __active_result_22146_alt_22149 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_22165, 0), ))
                            _short_circuit_24172 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7f84c8af587b443587936732cb63ec1f(__active_22141_alt_22157, _G_T_22165, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_in_dense_22159, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22146_alt_22149, _short_circuit_24172, finch_size(__active_22141_alt_22157, 0), finch_size(_G_T_22165, 0))
                            _short_circuit_24172 = glam_release!(_short_circuit_24172, glam_args)
                        else
                            _push_pull_condition_22190 = glam_release!(_push_pull_condition_22190, glam_args)
                            __active_result_22146_alt_22149 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_b8685943c23d40dab2814739b4655141(__active_22141_alt_22157, G, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_in_dense_22159, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22146_alt_22149, finch_size(__active_22141_alt_22157, 0), finch_size(G, 1))
                        end
                        __active_result_22146_stored_22155 = glam_dimension_size(__active_result_22146_alt_22149, 0)
                        __active_result_22146_use_dense_22152 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5148be0344724cac966ac3f565202ac7(__active_result_22146_stored_22155, __active_result_22146_alt_22149, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22146_use_dense_22152)
                        __active_result_22146_stored_22155 = glam_release!(__active_result_22146_stored_22155, glam_args)
                        if __active_result_22146_use_dense_22152[]
                            _active_result_22146 = glam_release!(_active_result_22146, glam_args)
                            _active_result_22146 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_22146_alt_22149, 0), ))
                            (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_bff87d0ec1994c45900acf4e9c27dd99(__active_result_22146_alt_22149, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_22146, finch_size(__active_result_22146_alt_22149, 0))
                        end
                    end
                end
                __active_result_22146_in_dense_22151 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, __active_result_22146_use_dense_22152, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e7254ef8af7d4007b68e492ef4406a33(__active_result_22146_use_dense_22152, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22146_in_dense_22151)
                if __active_result_22146_use_dense_22152[]
                    __active_result_22146_use_dense_22152 = glam_release!(__active_result_22146_use_dense_22152, glam_args)
                    _push_pull_cost_22194 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_22195 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_22196 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _push_pull_condition_22196, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_99e216efdcc149debc750b0db4a11541(_active_result_22146, _G_T_22165, __G_T_22191_stored_22192, weight, G, _G_stored_22167, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _active_22141, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_22194, _push_pull_cost_22195, _push_pull_condition_22196)
                    _push_pull_cost_22194 = glam_release!(_push_pull_cost_22194, glam_args)
                    _push_pull_cost_22195 = glam_release!(_push_pull_cost_22195, glam_args)
                    if _push_pull_condition_22196[]
                        _push_pull_condition_22196 = glam_release!(_push_pull_condition_22196, glam_args)
                        _new_rank_new_22143 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_22146, 0), ))
                        _short_circuit_24561 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _new_rank_new_22143, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_4dbe0d7cb66a483d85f2c21db8e2b5a2(_active_result_22146, _G_T_22165, weight, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_stored_22167, _active_22141, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_22143, _short_circuit_24561, finch_size(_active_result_22146, 0), finch_size(_G_T_22165, 1))
                        _short_circuit_24561 = glam_release!(_short_circuit_24561, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_22196 = glam_release!(_push_pull_condition_22196, glam_args)
                        _new_rank_new_22143 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_22146, 0), ))
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _new_rank_new_22143, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_102dd6ac4cec46a2a3048768db68420e(_active_result_22146, G, weight, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_22143, finch_size(_active_result_22146, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_22144 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_22146, 0), ))
                    (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_merged_22144, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_a8641681d2d94986bc3f316ed2f25f8c(_active_result_22146, _new_rank_new_22143, _new_rank_last_22142, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_22144, finch_size(_active_result_22146, 0))
                    _new_rank_last_22142 = glam_release!(_new_rank_last_22142, glam_args)
                    _new_rank_new_22143 = glam_release!(_new_rank_new_22143, glam_args)
                else
                    __active_result_22146_use_dense_22152 = glam_release!(__active_result_22146_use_dense_22152, glam_args)
                    ___active_result_22146_alt_22149_stored_22198 = glam_dimension_size(__active_result_22146_alt_22149, 0)
                    _push_pull_cost_22201 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_22202 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_22203 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _push_pull_condition_22203, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d0348af7dcac43759cf67201c97afd3d(___active_result_22146_alt_22149_stored_22198, _G_T_22165, __G_T_22197_stored_22199, weight, G, _G_stored_22167, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_22201, _push_pull_cost_22202, _push_pull_condition_22203)
                    ___active_result_22146_alt_22149_stored_22198 = glam_release!(___active_result_22146_alt_22149_stored_22198, glam_args)
                    _push_pull_cost_22201 = glam_release!(_push_pull_cost_22201, glam_args)
                    _push_pull_cost_22202 = glam_release!(_push_pull_cost_22202, glam_args)
                    if _push_pull_condition_22203[]
                        _push_pull_condition_22203 = glam_release!(_push_pull_condition_22203, glam_args)
                        _new_rank_new_22143 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_22146_alt_22149, 0), ))
                        _short_circuit_24830 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _new_rank_new_22143, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_8403ccdfe0b949179f6a5663f8d89453(__active_result_22146_alt_22149, _G_T_22165, weight, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_in_dense_22151, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_22143, _short_circuit_24830, finch_size(__active_result_22146_alt_22149, 0), finch_size(_G_T_22165, 1))
                        _short_circuit_24830 = glam_release!(_short_circuit_24830, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_22203 = glam_release!(_push_pull_condition_22203, glam_args)
                        _new_rank_new_22143 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_22146_alt_22149, 0), ))
                        (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _new_rank_new_22143, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_1d02fee1d99b4d35abf105590ebaf56f(__active_result_22146_alt_22149, G, weight, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_last_22142, _weight_prev_22140, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_22143, finch_size(__active_result_22146_alt_22149, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_22144 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_22146_alt_22149, 0), ))
                    (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _new_rank_merged_22144, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_f21755827a164ad7b632d637f3ed61da(__active_result_22146_alt_22149, _new_rank_new_22143, _new_rank_last_22142, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_22144, finch_size(__active_result_22146_alt_22149, 0))
                    _new_rank_last_22142 = glam_release!(_new_rank_last_22142, glam_args)
                    _new_rank_new_22143 = glam_release!(_new_rank_new_22143, glam_args)
                end
                _new_rank_last_22142 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_22144, 0), ))
                _new_rank_22132 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_22144, 0), ))
                rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _condition_22139 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _condition_22139, _new_rank_22132, _new_rank_last_22142, _weight_prev_22140, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_ceac112b6a3d4d6f994b560d3b20055a(_new_rank_merged_22144, teleport, rank, iter, max_iter, tolerance, __G_T_22165_stored_22166, __G_T_22171_stored_22172, __G_T_22177_stored_22179, __G_T_22184_stored_22186, __G_T_22191_stored_22192, __G_T_22197_stored_22199, __active_22141_alt_22157, __active_22141_in_dense_22159, __active_result_22146_alt_22149, __active_result_22146_in_dense_22151, _G_T_22165, _G_stored_22167, _active_22141, _active_result_22146, _weight_prev_22140, G, degree, _new_rank_last_22142, _new_rank_22132, rank_diff, _condition_22139, finch_size(_new_rank_merged_22144, 0), finch_size(rank, 0), finch_size(_new_rank_22132, 0))
                _new_rank_merged_22144 = glam_release!(_new_rank_merged_22144, glam_args)
                rank_diff = glam_release!(rank_diff, glam_args)
            end
            _condition_22139 = glam_release!(_condition_22139, glam_args)
            break
        end
        _condition_22139 = glam_release!(_condition_22139, glam_args)
        __active_result_22146_in_alt_22156 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_22141_in_dense_22159, __active_result_22146_in_alt_22156, rank, ) = kernel_fa61478eaf214a1a8fb6a2763c319ab0(__active_result_22146_in_dense_22151, __active_22141_in_dense_22159, rank, __active_result_22146_in_alt_22156)
        __active_22141_alt_22157 = glam_release!(__active_22141_alt_22157, glam_args)
        __active_result_22146_alt_22149 = glam_release!(__active_result_22146_alt_22149, glam_args)
        __active_result_22146_in_dense_22151 = glam_release!(__active_result_22146_in_dense_22151, glam_args)
        _active_22141 = glam_release!(_active_22141, glam_args)
        _active_result_22146 = glam_release!(_active_result_22146, glam_args)
        _degree_22130 = glam_release!(_degree_22130, glam_args)
        _new_rank_22132 = glam_release!(_new_rank_22132, glam_args)
        _new_rank_last_22142 = glam_release!(_new_rank_last_22142, glam_args)
        _weight_prev_22140 = glam_release!(_weight_prev_22140, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_22146_in_alt_22156[]
            __active_result_22146_in_alt_22156 = glam_release!(__active_result_22146_in_alt_22156, glam_args)
        else
            __active_result_22146_in_alt_22156 = glam_release!(__active_result_22146_in_alt_22156, glam_args)
        end
        __active_22141_in_alt_22164 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_22141_in_alt_22164, rank, ) = kernel_bf4162b5428640489ec42e8d39e757db(__active_22141_in_dense_22159, rank, __active_22141_in_alt_22164)
        __active_22141_in_dense_22159 = glam_release!(__active_22141_in_dense_22159, glam_args)
        if __active_22141_in_alt_22164[]
            __active_22141_in_alt_22164 = glam_release!(__active_22141_in_alt_22164, glam_args)
        else
            __active_22141_in_alt_22164 = glam_release!(__active_22141_in_alt_22164, glam_args)
        end
        break
    end
    _condition_22139 = glam_release!(_condition_22139, glam_args)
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
