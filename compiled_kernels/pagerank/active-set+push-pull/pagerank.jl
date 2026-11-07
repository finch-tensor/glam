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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#20954 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#20954, G, damping, max_iter, tolerance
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
# arguments: degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #degree#20951 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#20952 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#20960, #degree#20951, #rank#20952, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #rank#20952 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#20951 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#20969 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#20969, #rank#20952, #weight_prev#20961, G, degree, iter, max_iter, teleport, tolerance, weight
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#20952 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#20953 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#20960 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#20968 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#20962, #condition#20960, #init_arg#20968, #new_rank#20953, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#20960 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#20953 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#20986 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #condition#20960, #init_arg#20986, #new_rank#20953, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_37de375648d44854a2d00f35702f98c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v0,v6,v17,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 5
# arguments: #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#20960 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#20953 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#21000 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #condition#20960, #init_arg#21000, #new_rank#20953, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_05274520e1244c4688ef06d118a29cef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := true
        v19[] := finch_size(v0,0)
        return v1,v2,v3,v18,v4,v5,v0,v6,v7,v19,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 6
# arguments: ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#20960 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#20953 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #condition#20960, #new_rank#20953, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_71356f42c00b44ca81751f2abb7981fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := true
        return v0,v1,v2,v20,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 7
# arguments: #new_rank#20953 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20962_est#21003 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20962_use_dense#21002 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_use_dense#21002, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
    Finch.@finch_kernel function kernel_e912e4fcb2c24e07ae9b9a833b45cf0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v35 = 1:v21
            v18[v35] := (v0[v35] / v1[v35])
        end
        v19[] := min(finch_size(v2,0),finch_size(v3,0))
        v20[] := (v19[] > (0.1 * finch_size(v3,0)))
        return v4,v5,v2,v20,v6,v7,v8,v3,v9,v10,v11,v12,v1,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 8
# arguments: #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_use_dense#21002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_use_dense#21002, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = 1
    Finch.@finch_kernel function kernel_83c6aeedd7474fd9a2f59c52b039adce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        for v32 = 1:v19
            v18[v32] := (abs((v0[v32] - v1[v32])) > (0.0001 * abs(v0[v32])))
        end
        return v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v1
    end
end)

# block kernel 9
# arguments: #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_afcb706f5ac3459684a172d7eff9c93f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v31 = 1:v18
            if !isequal((abs((v0[v31] - v1[v31])) > (0.0001 * abs(v0[v31]))),false)
                v17[v31] <<Finch.initwrite(false)>>= (abs((v0[v31] - v1[v31])) > (0.0001 * abs(v0[v31])))
            end
        end
        return v2,v3,v17,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v16,v1
    end
end)

# block kernel 10
# arguments: ##active#20962_stored#21004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20962_use_dense#21002 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_use_dense#21002, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2daf0d8a357e4b45a1669c55d9ed1773(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v19,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 11
# arguments: ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_use_dense#21002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_use_dense#21002, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = 1
    Finch.@finch_kernel function kernel_f68ea4e3bc374ca49a8e897fa3824ded(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= false
        for v32 = 1:v19
            v18[v32] <<Finch.initwrite(false)>>= v0[v32]
        end
        return v1,v2,v0,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 12
# arguments: ##active#20962_use_dense#21002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active#20962_use_dense#21002, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ed4bfb44ca4d40a982d6b9b9b1c95a23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v19,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 13
# arguments: #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v19 = 1
    Finch.@finch_kernel function kernel_8ec342df88b349799b7e1531edd2805e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        for v32 = 1:v19
            if v0[v32]
                v2[v32] := v1[v32]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v12,v13,v14,v15,v16,v17,v18,v1
    end
end)

# block kernel 14
# arguments: #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#20962_stored#20973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#20976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20978 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #push_pull_condition#20978, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c54cc8821d144e45b0727813d745edc6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v21[] := (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v22[] := (v20[] <= v21[])
        return v2,v5,v6,v7,v8,v0,v4,v9,v10,v11,v22,v12,v3,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 15
# arguments: #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#20962_stored#20989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20972_stored#20990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_est#20991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20988, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_39be7271495b416da4f83983605e8e30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((max(finch_size(v0,0),1) * max(min(v1[],v2[]),1)),finch_size(v3,0))
        v22[] := (v21[] > (0.1 * finch_size(v3,0)))
        return v4,v5,v6,v7,v8,v22,v0,v9,v10,v3,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 16
# arguments: #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#21834 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20988, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v20 = Finch.ShortCircuitScalar{false, Bool}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_37a19de4b9a34c779677c8e42ea967c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= false
        for v34 = 1:v22
            v20 .= false
            for v35 = 1:v21
                v20[] |= Finch.and(v0[v35],v1[v35,v34])
            end
            v19[v34] |= v20[]
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v0,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 17
# arguments: #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#21892 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.ShortCircuitScalar{false, Bool}()
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_0002148e8709479e896ba852e97408af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= false
        for v33 = 1:v21
            v19 .= false
            for v34 = 1:v20
                v19[] |= Finch.and(v0[v34],v1[v34,v33])
            end
            if !isequal(v19[],false)
                v18[v33] |= v19[]
            end
        end
        return v2,v3,v4,v5,v18,v1,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 18
# arguments: ##active_result#20967_stored#20992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20988, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_25e3f31a131846f5af83cc4313355bf4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v1,v20,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 19
# arguments: ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20988, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = 1
    Finch.@finch_kernel function kernel_19ffacb6879b49119e94d5999a59c59e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= false
        for v33 = 1:v20
            v19[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 20
# arguments: ##active_result#20967_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5a9705b657a5466dae7ea601e25b2bb4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v20,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 21
# arguments: ##active#20962_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_est#20996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20993, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3c6fdf09d04b4dab871004ebbf6064f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v22[] := (v21[] > (0.1 * finch_size(v3,0)))
        return v4,v5,v6,v7,v8,v22,v9,v10,v11,v3,v12,v13,v1,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 22
# arguments: #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20993, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_21f24d5b05b74394845f4d8c510fc57a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v19 .= false
        for v33 = 1:v20
            if !isequal(v0[v33],false)
                for v34 = 1:v22
                    v19[v34] |= Finch.and(v0[v33],v1[v34,v33])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v0,v19,v10,v11,v1,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 23
# arguments: #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_272f7e098a054027a0272a601a064c49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= false
        for v32 = 1:v19
            if !isequal(v0[v32],false)
                for v33 = 1:v21
                    if !isequal(Finch.and(v0[v32],v1[v33,v32]),false)
                        v18[v33] |= Finch.and(v0[v32],v1[v33,v32])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v18,v6,v7,v0,v8,v9,v10,v1,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 24
# arguments: ##active_result#20967_stored#20997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20993, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_25e3f31a131846f5af83cc4313355bf4

# block kernel 25
# arguments: ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20993, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_19ffacb6879b49119e94d5999a59c59e

# block kernel 26
# arguments: ##active_result#20967_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_5a9705b657a5466dae7ea601e25b2bb4

# block kernel 27
# arguments: ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v19 = 1
    Finch.@finch_kernel function kernel_b9da4fedf8974163965af758b33e11ba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        for v32 = 1:v19
            if v0[v32]
                v2[v32] := v1[v32]
            end
        end
        return v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v2,v12,v13,v14,v15,v16,v17,v18,v1
    end
end)

# block kernel 28
# arguments: #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#20962_stored#20973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#20976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20978 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #push_pull_condition#20978, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_c54cc8821d144e45b0727813d745edc6

# block kernel 29
# arguments: #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#20962_stored#20989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20972_stored#20990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_est#20991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20988, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_39be7271495b416da4f83983605e8e30

# block kernel 30
# arguments: ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#22561 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20988, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v20 = Finch.ShortCircuitScalar{false, Bool}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_d15c29854a7446f59a4997da653e8f4e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= false
        for v34 = 1:v22
            v20 .= false
            for v35 = 1:v21
                v20[] |= Finch.and(v0[Finch.follow(v35)],v1[v35,v34])
            end
            v19[v34] |= v20[]
        end
        return v2,v3,v0,v4,v5,v6,v1,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 31
# arguments: ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#22619 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.ShortCircuitScalar{false, Bool}()
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_dd8daac475de42888ff7e20dfa6d1f9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= false
        for v33 = 1:v21
            v19 .= false
            for v34 = 1:v20
                v19[] |= Finch.and(v0[Finch.follow(v34)],v1[v34,v33])
            end
            if !isequal(v19[],false)
                v18[v33] |= v19[]
            end
        end
        return v2,v3,v0,v4,v18,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 32
# arguments: ##active_result#20967_stored#20992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20988, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_25e3f31a131846f5af83cc4313355bf4

# block kernel 33
# arguments: ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20988, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_19ffacb6879b49119e94d5999a59c59e

# block kernel 34
# arguments: ##active_result#20967_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_5a9705b657a5466dae7ea601e25b2bb4

# block kernel 35
# arguments: ##active#20962_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_est#20996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20993, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_3c6fdf09d04b4dab871004ebbf6064f0

# block kernel 36
# arguments: ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20993, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_7542d203721b4e60981e921055bbeae1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v19 .= false
        for v33 = 1:v20
            if !isequal(v0[v33],false)
                for v34 = 1:v22
                    v19[v34] |= Finch.and(v0[v33],v1[v34,v33])
                end
            end
        end
        return v2,v3,v0,v4,v5,v6,v7,v8,v9,v19,v10,v11,v1,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 37
# arguments: ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_811156bc4a8842a39c24d9bf5682be8e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= false
        for v32 = 1:v19
            if !isequal(v0[v32],false)
                for v33 = 1:v21
                    if !isequal(Finch.and(v0[v32],v1[v33,v32]),false)
                        v18[v33] |= Finch.and(v0[v32],v1[v33,v32])
                    end
                end
            end
        end
        return v2,v3,v0,v4,v18,v5,v6,v7,v8,v9,v10,v1,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 38
# arguments: ##active_result#20967_stored#20997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20993, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_25e3f31a131846f5af83cc4313355bf4

# block kernel 39
# arguments: ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_use_dense#20993, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_19ffacb6879b49119e94d5999a59c59e

# block kernel 40
# arguments: ##active_result#20967_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_5a9705b657a5466dae7ea601e25b2bb4

# block kernel 41
# arguments: #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20984 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #push_pull_condition#20984, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_34de94dd33e047f6912b4840681a194f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v21[] := (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(finch_size(v0,0),v5[]),1))
        v22[] := (v20[] <= v21[])
        return v6,v2,v7,v8,v9,v10,v1,v5,v11,v0,v12,v22,v13,v4,v14,v15,v16,v17,v18,v19,v3
    end
end)

# block kernel 42
# arguments: #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#20964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#23293 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #new_rank_new#20964, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v21 = Finch.ShortCircuitScalar{0.0, Float64}()
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_d7aadd7346f94505802db9c463fa526d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= 0.0
        for v36 = 1:v22
            if !isequal(v0[v36],false)
                v21 .= 0.0
                for v37 = 1:v24
                    v21[] += (ifelse(v0[v36],1,0) * v1[v37,v36] * v2[v37])
                end
                v20[v36] += v21[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v0,v11,v20,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 43
# arguments: #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#20964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #new_rank_new#20964, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_2da6f41e0da64c68aeb2b84240bac5bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        for v35 = 1:v22
            if !isequal(v2[v35],0.0)
                for v36 = 1:v21
                    v20[v36] += (ifelse(v0[v36],1,0) * v1[v36,v35] * v2[v35])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v20,v13,v1,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 44
# arguments: #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#20964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#20965 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_merged#20965, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_67f2a040ea4746239f4b89e6b3bc1224(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v35 = 1:v21
            v20[v35] := ifelse(v0[v35],v1[v35],v2[v35])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v20,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 45
# arguments: ###active_result#20967_alt#20985_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20984 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #push_pull_condition#20984, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_73f2026e77814201b8af2eaf562ae3c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v22[] := (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(v0[],v5[]),1))
        v23[] := (v21[] <= v22[])
        return v6,v2,v7,v8,v9,v10,v1,v5,v11,v12,v13,v23,v14,v4,v15,v16,v17,v18,v19,v20,v3
    end
end)

# block kernel 46
# arguments: ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#20964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#23530 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #new_rank_new#20964, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v21 = Finch.ShortCircuitScalar{0.0, Float64}()
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_4a8c64f3978749aaaf8be72bd59f8a3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= 0.0
        for v36 = 1:v22
            if !isequal(v0[v36],false)
                v21 .= 0.0
                for v37 = 1:v24
                    v21[] += (ifelse(v0[v36],1,0) * v1[v37,v36] * v2[v37])
                end
                v20[v36] += v21[]
            end
        end
        return v3,v4,v5,v6,v0,v7,v1,v8,v9,v10,v11,v20,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 47
# arguments: ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#20964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_last#20963, #new_rank_new#20964, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_f1d2b065fa3c4e3db6a2330e6bd37711(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        for v35 = 1:v22
            if !isequal(v2[v35],0.0)
                for v36 = 1:v21
                    v20[v36] += (ifelse(v0[Finch.follow(v36)],1,0) * v1[v36,v35] * v2[v35])
                end
            end
        end
        return v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v20,v13,v1,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 48
# arguments: ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_new#20964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#20965 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #new_rank_merged#20965, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_496727793eab48ce8c8bd3bcfbc37ccd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= 0.0
        for v35 = 1:v21
            v20[v35] <<Finch.initwrite(0.0)>>= ifelse(v0[v35],v1[v35],v2[v35])
        end
        return v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v20,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 49
# arguments: #new_rank_merged#20965 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20972_stored#20974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20979_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20962_alt#20999 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#20967_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20972 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20962 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#20967 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#20961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#20963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#20953 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#20960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20972_stored#20974, ##G_T#20979_stored#20980, ##active#20962_alt#20999, ##active#20962_in_dense#21001, ##active_result#20967_alt#20985, ##active_result#20967_in_dense#20987, #G_T#20972, #G_stored#20975, #active#20962, #active_result#20967, #condition#20960, #new_rank#20953, #new_rank_last#20963, #weight_prev#20961, G, degree, iter, max_iter, rank, teleport, tolerance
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
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v24 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_ac53424f0dd649358361c8c0804e3244(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v36)
        v19 .= 0.0
        for v37 = 1:v23
            v19[v37] <<Finch.initwrite(0.0)>>= v0[v37]
        end
        for v38 = 1:v23
            v20[v38] := (v0[v38] + v1[])
        end
        v21 .= 0.0
        for v39 = 1:v24
            v21[] += abs((v2[v39] - v20[v39]))
        end
        v2 .= 0.0
        for v40 = 1:v36
            v2[v40] <<Finch.initwrite(0.0)>>= v20[v40]
        end
        v3[] += 1
        v22[] := Finch.and((v3[] < v4[]),(v21[] > v5[]))
        return v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v20,v19,v16,v17,v18,v3,v4,v2,v1,v5
    end
end)

# block kernel 50
# arguments: ##active_result#20967_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#20967_in_alt#20998 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20962_in_dense#21001, ##active_result#20967_in_alt#20998, rank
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

# block kernel 51
# arguments: ##active#20962_in_dense#21001 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#20962_in_alt#21005 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20962_in_alt#21005, rank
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
    local _init_arg_20954, rank, degree, _degree_20951, teleport, _rank_20952, rank_diff, iter, _condition_20960, weight, _weight_prev_20961, _init_arg_20969, _active_20962, new_rank, _new_rank_20953, _init_arg_20968, _new_rank_last_20963, _active_result_20967, _G_T_20972, _G_stored_20975, __G_T_20972_stored_20974, __G_T_20979_stored_20980, _init_arg_20986, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _init_arg_21000, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_20962_est_21003, __active_20962_use_dense_21002, __active_20962_stored_21004, __active_20962_stored_20973, _push_pull_cost_20976, _push_pull_cost_20977, _push_pull_condition_20978, __active_20962_stored_20989, __G_T_20972_stored_20990, __active_result_20967_est_20991, __active_result_20967_use_dense_20988, _short_circuit_21834, _short_circuit_21892, __active_result_20967_stored_20992, __active_20962_stored_20994, _G_stored_20995, __active_result_20967_est_20996, __active_result_20967_use_dense_20993, __active_result_20967_stored_20997, _short_circuit_22561, _short_circuit_22619, _push_pull_cost_20982, _push_pull_cost_20983, _push_pull_condition_20984, _new_rank_new_20964, _short_circuit_23293, _new_rank_merged_20965, ___active_result_20967_alt_20985_stored_21006, _short_circuit_23530, __active_result_20967_in_alt_20998, __active_20962_in_alt_21005
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_20954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_20954, G, damping, max_iter, tolerance, ) = kernel_2ed3807c6fee4f9eb20a49107573fea4(G, damping, max_iter, tolerance, _init_arg_20954)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_20954[]))), Int(_init_arg_20954[])))
    _init_arg_20954 = glam_release!(_init_arg_20954, glam_args)
    degree = glam_outdegree(G)
    _degree_20951 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(degree, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_20952 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_20960 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_20960, _degree_20951, _rank_20952, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_2b2b74bb0af1479eaf5f84acd84c1624(degree, damping, G, rank, max_iter, tolerance, _degree_20951, teleport, _rank_20952, rank_diff, iter, _condition_20960, finch_size(degree, 0), finch_size(rank, 0), finch_size(_degree_20951, 0), finch_size(_rank_20952, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_20960[]
        _condition_20960 = glam_release!(_condition_20960, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_20952, 0), ))
        _weight_prev_20961 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_20952, 0), ))
        _init_arg_20969 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_20969, _rank_20952, _weight_prev_20961, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_adadcafbe374486db4691258e446205a(_rank_20952, _degree_20951, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_20961, _init_arg_20969, finch_size(_rank_20952, 0), finch_size(weight, 0))
        _degree_20951 = glam_release!(_degree_20951, glam_args)
        rank = glam_release!(rank, glam_args)
        _active_20962 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_20969[]))), Int(_init_arg_20969[])))
        _init_arg_20969 = glam_release!(_init_arg_20969, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_20953 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_20960 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_20968 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_20962, _condition_20960, _init_arg_20968, _new_rank_20953, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_a4fa2933c29d43d9b4fdfa897d4cfa7f(G, weight, teleport, _rank_20952, iter, max_iter, tolerance, _active_20962, _weight_prev_20961, degree, new_rank, _new_rank_20953, rank_diff, rank, _condition_20960, _init_arg_20968, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_20952, 0), finch_size(new_rank, 0), finch_size(_new_rank_20953, 0))
        _rank_20952 = glam_release!(_rank_20952, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_20967 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_20968[]))), Int(_init_arg_20968[])))
        _init_arg_20968 = glam_release!(_init_arg_20968, glam_args)
        _G_T_20972 = glam_transpose(G, (1, 0,))
        _G_stored_20975 = glam_dimension_size(G, 1)
        __G_T_20972_stored_20974 = glam_dimension_size(_G_T_20972, 1)
        __G_T_20979_stored_20980 = glam_dimension_size(_G_T_20972, 1)
        _init_arg_20986 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _condition_20960, _init_arg_20986, _new_rank_20953, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_37de375648d44854a2d00f35702f98c4(_active_result_20967, __G_T_20972_stored_20974, __G_T_20979_stored_20980, _G_T_20972, _G_stored_20975, _active_20962, _condition_20960, _new_rank_20953, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, _init_arg_20986)
        __active_result_20967_alt_20985 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_20986[]))), Int(_init_arg_20986[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_20986[])), Finch.PlusOneVector(Int64[])))
        _init_arg_20986 = glam_release!(_init_arg_20986, glam_args)
        __active_result_20967_in_dense_20987 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_21000 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _condition_20960, _init_arg_21000, _new_rank_20953, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_05274520e1244c4688ef06d118a29cef(_active_20962, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_result_20967, _condition_20960, _new_rank_20953, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_20967_in_dense_20987, _init_arg_21000)
        __active_20962_alt_20999 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_21000[]))), Int(_init_arg_21000[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_21000[])), Finch.PlusOneVector(Int64[])))
        _init_arg_21000 = glam_release!(_init_arg_21000, glam_args)
        __active_20962_in_dense_21001 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _condition_20960, _new_rank_20953, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_71356f42c00b44ca81751f2abb7981fe(__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _condition_20960, _new_rank_20953, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, __active_20962_in_dense_21001)
        while _condition_20960[]
            _condition_20960 = glam_release!(_condition_20960, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_20953, 0), ))
            __active_20962_est_21003 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            __active_20962_use_dense_21002 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_use_dense_21002, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e912e4fcb2c24e07ae9b9a833b45cf0b(_new_rank_20953, degree, __active_20962_alt_20999, _active_20962, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, iter, max_iter, rank, teleport, tolerance, weight, __active_20962_est_21003, __active_20962_use_dense_21002, finch_size(_new_rank_20953, 0))
            __active_20962_est_21003 = glam_release!(__active_20962_est_21003, glam_args)
            __active_20962_in_dense_21001 = glam_release!(__active_20962_in_dense_21001, glam_args)
            __active_result_20967_in_dense_20987 = glam_release!(__active_result_20967_in_dense_20987, glam_args)
            _new_rank_20953 = glam_release!(_new_rank_20953, glam_args)
            if __active_20962_use_dense_21002[]
                _active_20962 = glam_release!(_active_20962, glam_args)
                _active_20962 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_weight_prev_20961, 0), ))
                (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_use_dense_21002, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_83c6aeedd7474fd9a2f59c52b039adce(_weight_prev_20961, weight, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_use_dense_21002, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_result_20967, _new_rank_last_20963, G, degree, iter, max_iter, rank, teleport, tolerance, _active_20962, finch_size(_weight_prev_20961, 0))
            else
                __active_20962_alt_20999 = glam_release!(__active_20962_alt_20999, glam_args)
                __active_20962_alt_20999 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_20961, 0), ))
                (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_afcb706f5ac3459684a172d7eff9c93f(_weight_prev_20961, weight, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, G, degree, iter, max_iter, rank, teleport, tolerance, __active_20962_alt_20999, finch_size(_weight_prev_20961, 0))
                __active_20962_use_dense_21002 = glam_release!(__active_20962_use_dense_21002, glam_args)
                __active_20962_stored_21004 = glam_dimension_size(__active_20962_alt_20999, 0)
                __active_20962_use_dense_21002 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_use_dense_21002, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_2daf0d8a357e4b45a1669c55d9ed1773(__active_20962_stored_21004, __active_20962_alt_20999, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_20962_use_dense_21002)
                __active_20962_stored_21004 = glam_release!(__active_20962_stored_21004, glam_args)
                if __active_20962_use_dense_21002[]
                    _active_20962 = glam_release!(_active_20962, glam_args)
                    _active_20962 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_20962_alt_20999, 0), ))
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_use_dense_21002, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_f68ea4e3bc374ca49a8e897fa3824ded(__active_20962_alt_20999, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_use_dense_21002, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_20962, finch_size(__active_20962_alt_20999, 0))
                end
            end
            __active_20962_in_dense_21001 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_20962_use_dense_21002, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ed4bfb44ca4d40a982d6b9b9b1c95a23(__active_20962_use_dense_21002, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_20962_in_dense_21001)
            if __active_20962_use_dense_21002[]
                __active_20962_use_dense_21002 = glam_release!(__active_20962_use_dense_21002, glam_args)
                (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8ec342df88b349799b7e1531edd2805e(_active_20962, weight, _weight_prev_20961, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_result_20967, _new_rank_last_20963, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_20962, 0))
                __active_20962_stored_20973 = glam_dimension_size(_active_20962, 0)
                _push_pull_cost_20976 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_20977 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_20978 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _push_pull_condition_20978, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c54cc8821d144e45b0727813d745edc6(_G_T_20972, __active_20962_stored_20973, __G_T_20972_stored_20974, G, _G_stored_20975, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_20976, _push_pull_cost_20977, _push_pull_condition_20978)
                __active_20962_stored_20973 = glam_release!(__active_20962_stored_20973, glam_args)
                _push_pull_cost_20976 = glam_release!(_push_pull_cost_20976, glam_args)
                _push_pull_cost_20977 = glam_release!(_push_pull_cost_20977, glam_args)
                if _push_pull_condition_20978[]
                    _push_pull_condition_20978 = glam_release!(_push_pull_condition_20978, glam_args)
                    __active_20962_stored_20989 = glam_dimension_size(_active_20962, 0)
                    __G_T_20972_stored_20990 = glam_dimension_size(_G_T_20972, 1)
                    __active_result_20967_est_20991 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_result_20967_use_dense_20988 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20988, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_39be7271495b416da4f83983605e8e30(_G_T_20972, __active_20962_stored_20989, __G_T_20972_stored_20990, _active_result_20967, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_est_20991, __active_result_20967_use_dense_20988)
                    __G_T_20972_stored_20990 = glam_release!(__G_T_20972_stored_20990, glam_args)
                    __active_20962_stored_20989 = glam_release!(__active_20962_stored_20989, glam_args)
                    __active_result_20967_est_20991 = glam_release!(__active_result_20967_est_20991, glam_args)
                    if __active_result_20967_use_dense_20988[]
                        _active_result_20967 = glam_release!(_active_result_20967, glam_args)
                        _active_result_20967 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_20972, 0), ))
                        _short_circuit_21834 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20988, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_37a19de4b9a34c779677c8e42ea967c0(_active_20962, _G_T_20972, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20988, _G_stored_20975, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20967, _short_circuit_21834, finch_size(_active_20962, 0), finch_size(_G_T_20972, 0))
                        _short_circuit_21834 = glam_release!(_short_circuit_21834, glam_args)
                    else
                        __active_result_20967_alt_20985 = glam_release!(__active_result_20967_alt_20985, glam_args)
                        __active_result_20967_alt_20985 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_20972, 0), ))
                        _short_circuit_21892 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_0002148e8709479e896ba852e97408af(_active_20962, _G_T_20972, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, _G_stored_20975, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_alt_20985, _short_circuit_21892, finch_size(_active_20962, 0), finch_size(_G_T_20972, 0))
                        __active_result_20967_use_dense_20988 = glam_release!(__active_result_20967_use_dense_20988, glam_args)
                        _short_circuit_21892 = glam_release!(_short_circuit_21892, glam_args)
                        __active_result_20967_stored_20992 = glam_dimension_size(__active_result_20967_alt_20985, 0)
                        __active_result_20967_use_dense_20988 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20988, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25e3f31a131846f5af83cc4313355bf4(__active_result_20967_stored_20992, __active_result_20967_alt_20985, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_use_dense_20988)
                        __active_result_20967_stored_20992 = glam_release!(__active_result_20967_stored_20992, glam_args)
                        if __active_result_20967_use_dense_20988[]
                            _active_result_20967 = glam_release!(_active_result_20967, glam_args)
                            _active_result_20967 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_20967_alt_20985, 0), ))
                            (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20988, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_19ffacb6879b49119e94d5999a59c59e(__active_result_20967_alt_20985, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_use_dense_20988, _G_T_20972, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20967, finch_size(__active_result_20967_alt_20985, 0))
                        end
                    end
                    __active_result_20967_in_dense_20987 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5a9705b657a5466dae7ea601e25b2bb4(__active_result_20967_use_dense_20988, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_in_dense_20987)
                    __active_result_20967_use_dense_20988 = glam_release!(__active_result_20967_use_dense_20988, glam_args)
                else
                    _push_pull_condition_20978 = glam_release!(_push_pull_condition_20978, glam_args)
                    __active_20962_stored_20994 = glam_dimension_size(_active_20962, 0)
                    _G_stored_20995 = glam_dimension_size(G, 1)
                    __active_result_20967_est_20996 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_result_20967_use_dense_20993 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_3c6fdf09d04b4dab871004ebbf6064f0(__active_20962_stored_20994, G, _G_stored_20995, _active_result_20967, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_est_20996, __active_result_20967_use_dense_20993)
                    __active_20962_stored_20994 = glam_release!(__active_20962_stored_20994, glam_args)
                    __active_result_20967_est_20996 = glam_release!(__active_result_20967_est_20996, glam_args)
                    _G_stored_20995 = glam_release!(_G_stored_20995, glam_args)
                    if __active_result_20967_use_dense_20993[]
                        _active_result_20967 = glam_release!(_active_result_20967, glam_args)
                        _active_result_20967 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_21f24d5b05b74394845f4d8c510fc57a(_active_20962, G, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20967, finch_size(_active_20962, 0), finch_size(G, 1))
                    else
                        __active_result_20967_alt_20985 = glam_release!(__active_result_20967_alt_20985, glam_args)
                        __active_result_20967_alt_20985 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_272f7e098a054027a0272a601a064c49(_active_20962, G, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, _G_T_20972, _G_stored_20975, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_alt_20985, finch_size(_active_20962, 0), finch_size(G, 1))
                        __active_result_20967_use_dense_20993 = glam_release!(__active_result_20967_use_dense_20993, glam_args)
                        __active_result_20967_stored_20997 = glam_dimension_size(__active_result_20967_alt_20985, 0)
                        __active_result_20967_use_dense_20993 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25e3f31a131846f5af83cc4313355bf4(__active_result_20967_stored_20997, __active_result_20967_alt_20985, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_use_dense_20993)
                        __active_result_20967_stored_20997 = glam_release!(__active_result_20967_stored_20997, glam_args)
                        if __active_result_20967_use_dense_20993[]
                            _active_result_20967 = glam_release!(_active_result_20967, glam_args)
                            _active_result_20967 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_20967_alt_20985, 0), ))
                            (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_19ffacb6879b49119e94d5999a59c59e(__active_result_20967_alt_20985, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20967, finch_size(__active_result_20967_alt_20985, 0))
                        end
                    end
                    __active_result_20967_in_dense_20987 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5a9705b657a5466dae7ea601e25b2bb4(__active_result_20967_use_dense_20993, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_in_dense_20987)
                    __active_result_20967_use_dense_20993 = glam_release!(__active_result_20967_use_dense_20993, glam_args)
                end
            else
                __active_20962_use_dense_21002 = glam_release!(__active_20962_use_dense_21002, glam_args)
                (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_b9da4fedf8974163965af758b33e11ba(__active_20962_alt_20999, weight, _weight_prev_20961, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_20962_alt_20999, 0))
                __active_20962_stored_20973 = glam_dimension_size(__active_20962_alt_20999, 0)
                _push_pull_cost_20976 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_20977 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_20978 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _push_pull_condition_20978, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c54cc8821d144e45b0727813d745edc6(_G_T_20972, __active_20962_stored_20973, __G_T_20972_stored_20974, G, _G_stored_20975, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_20976, _push_pull_cost_20977, _push_pull_condition_20978)
                __active_20962_stored_20973 = glam_release!(__active_20962_stored_20973, glam_args)
                _push_pull_cost_20976 = glam_release!(_push_pull_cost_20976, glam_args)
                _push_pull_cost_20977 = glam_release!(_push_pull_cost_20977, glam_args)
                if _push_pull_condition_20978[]
                    _push_pull_condition_20978 = glam_release!(_push_pull_condition_20978, glam_args)
                    __active_20962_stored_20989 = glam_dimension_size(__active_20962_alt_20999, 0)
                    __G_T_20972_stored_20990 = glam_dimension_size(_G_T_20972, 1)
                    __active_result_20967_est_20991 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_result_20967_use_dense_20988 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20988, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_39be7271495b416da4f83983605e8e30(_G_T_20972, __active_20962_stored_20989, __G_T_20972_stored_20990, _active_result_20967, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_est_20991, __active_result_20967_use_dense_20988)
                    __G_T_20972_stored_20990 = glam_release!(__G_T_20972_stored_20990, glam_args)
                    __active_20962_stored_20989 = glam_release!(__active_20962_stored_20989, glam_args)
                    __active_result_20967_est_20991 = glam_release!(__active_result_20967_est_20991, glam_args)
                    if __active_result_20967_use_dense_20988[]
                        _active_result_20967 = glam_release!(_active_result_20967, glam_args)
                        _active_result_20967 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_20972, 0), ))
                        _short_circuit_22561 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20988, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d15c29854a7446f59a4997da653e8f4e(__active_20962_alt_20999, _G_T_20972, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20988, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20967, _short_circuit_22561, finch_size(__active_20962_alt_20999, 0), finch_size(_G_T_20972, 0))
                        _short_circuit_22561 = glam_release!(_short_circuit_22561, glam_args)
                    else
                        __active_result_20967_alt_20985 = glam_release!(__active_result_20967_alt_20985, glam_args)
                        __active_result_20967_alt_20985 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_20972, 0), ))
                        _short_circuit_22619 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_dd8daac475de42888ff7e20dfa6d1f9d(__active_20962_alt_20999, _G_T_20972, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_in_dense_21001, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_alt_20985, _short_circuit_22619, finch_size(__active_20962_alt_20999, 0), finch_size(_G_T_20972, 0))
                        __active_result_20967_use_dense_20988 = glam_release!(__active_result_20967_use_dense_20988, glam_args)
                        _short_circuit_22619 = glam_release!(_short_circuit_22619, glam_args)
                        __active_result_20967_stored_20992 = glam_dimension_size(__active_result_20967_alt_20985, 0)
                        __active_result_20967_use_dense_20988 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20988, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25e3f31a131846f5af83cc4313355bf4(__active_result_20967_stored_20992, __active_result_20967_alt_20985, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_use_dense_20988)
                        __active_result_20967_stored_20992 = glam_release!(__active_result_20967_stored_20992, glam_args)
                        if __active_result_20967_use_dense_20988[]
                            _active_result_20967 = glam_release!(_active_result_20967, glam_args)
                            _active_result_20967 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_20967_alt_20985, 0), ))
                            (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20988, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_19ffacb6879b49119e94d5999a59c59e(__active_result_20967_alt_20985, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_use_dense_20988, _G_T_20972, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20967, finch_size(__active_result_20967_alt_20985, 0))
                        end
                    end
                    __active_result_20967_in_dense_20987 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5a9705b657a5466dae7ea601e25b2bb4(__active_result_20967_use_dense_20988, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_in_dense_20987)
                    __active_result_20967_use_dense_20988 = glam_release!(__active_result_20967_use_dense_20988, glam_args)
                else
                    _push_pull_condition_20978 = glam_release!(_push_pull_condition_20978, glam_args)
                    __active_20962_stored_20994 = glam_dimension_size(__active_20962_alt_20999, 0)
                    _G_stored_20995 = glam_dimension_size(G, 1)
                    __active_result_20967_est_20996 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_result_20967_use_dense_20993 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_3c6fdf09d04b4dab871004ebbf6064f0(__active_20962_stored_20994, G, _G_stored_20995, _active_result_20967, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_est_20996, __active_result_20967_use_dense_20993)
                    __active_20962_stored_20994 = glam_release!(__active_20962_stored_20994, glam_args)
                    __active_result_20967_est_20996 = glam_release!(__active_result_20967_est_20996, glam_args)
                    _G_stored_20995 = glam_release!(_G_stored_20995, glam_args)
                    if __active_result_20967_use_dense_20993[]
                        _active_result_20967 = glam_release!(_active_result_20967, glam_args)
                        _active_result_20967 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7542d203721b4e60981e921055bbeae1(__active_20962_alt_20999, G, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20967, finch_size(__active_20962_alt_20999, 0), finch_size(G, 1))
                    else
                        __active_result_20967_alt_20985 = glam_release!(__active_result_20967_alt_20985, glam_args)
                        __active_result_20967_alt_20985 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_811156bc4a8842a39c24d9bf5682be8e(__active_20962_alt_20999, G, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_in_dense_21001, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_alt_20985, finch_size(__active_20962_alt_20999, 0), finch_size(G, 1))
                        __active_result_20967_use_dense_20993 = glam_release!(__active_result_20967_use_dense_20993, glam_args)
                        __active_result_20967_stored_20997 = glam_dimension_size(__active_result_20967_alt_20985, 0)
                        __active_result_20967_use_dense_20993 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25e3f31a131846f5af83cc4313355bf4(__active_result_20967_stored_20997, __active_result_20967_alt_20985, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_use_dense_20993)
                        __active_result_20967_stored_20997 = glam_release!(__active_result_20967_stored_20997, glam_args)
                        if __active_result_20967_use_dense_20993[]
                            _active_result_20967 = glam_release!(_active_result_20967, glam_args)
                            _active_result_20967 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_result_20967_alt_20985, 0), ))
                            (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_19ffacb6879b49119e94d5999a59c59e(__active_result_20967_alt_20985, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_use_dense_20993, _G_T_20972, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_20967, finch_size(__active_result_20967_alt_20985, 0))
                        end
                    end
                    __active_result_20967_in_dense_20987 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5a9705b657a5466dae7ea601e25b2bb4(__active_result_20967_use_dense_20993, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_20967_in_dense_20987)
                    __active_result_20967_use_dense_20993 = glam_release!(__active_result_20967_use_dense_20993, glam_args)
                end
            end
            if __active_result_20967_in_dense_20987[]
                _push_pull_cost_20982 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_20983 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_20984 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _push_pull_condition_20984, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_34de94dd33e047f6912b4840681a194f(_active_result_20967, _G_T_20972, __G_T_20979_stored_20980, weight, G, _G_stored_20975, __G_T_20972_stored_20974, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _active_20962, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_20982, _push_pull_cost_20983, _push_pull_condition_20984)
                _push_pull_cost_20982 = glam_release!(_push_pull_cost_20982, glam_args)
                _push_pull_cost_20983 = glam_release!(_push_pull_cost_20983, glam_args)
                if _push_pull_condition_20984[]
                    _push_pull_condition_20984 = glam_release!(_push_pull_condition_20984, glam_args)
                    _new_rank_new_20964 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_20967, 0), ))
                    _short_circuit_23293 = Finch.ShortCircuitScalar{0.0, Float64}()
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _new_rank_new_20964, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_d7aadd7346f94505802db9c463fa526d(_active_result_20967, _G_T_20972, weight, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_20964, _short_circuit_23293, finch_size(_active_result_20967, 0), finch_size(_G_T_20972, 1))
                    _short_circuit_23293 = glam_release!(_short_circuit_23293, glam_args)
                    weight = glam_release!(weight, glam_args)
                else
                    _push_pull_condition_20984 = glam_release!(_push_pull_condition_20984, glam_args)
                    _new_rank_new_20964 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_20967, 0), ))
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _new_rank_new_20964, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_2da6f41e0da64c68aeb2b84240bac5bd(_active_result_20967, G, weight, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_20964, finch_size(_active_result_20967, 0), finch_size(G, 0))
                    weight = glam_release!(weight, glam_args)
                end
                _new_rank_merged_20965 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_20967, 0), ))
                (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_merged_20965, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_67f2a040ea4746239f4b89e6b3bc1224(_active_result_20967, _new_rank_new_20964, _new_rank_last_20963, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_20965, finch_size(_active_result_20967, 0))
                _new_rank_last_20963 = glam_release!(_new_rank_last_20963, glam_args)
                _new_rank_new_20964 = glam_release!(_new_rank_new_20964, glam_args)
            else
                ___active_result_20967_alt_20985_stored_21006 = glam_dimension_size(__active_result_20967_alt_20985, 0)
                _push_pull_cost_20982 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_20983 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_20984 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _push_pull_condition_20984, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_73f2026e77814201b8af2eaf562ae3c1(___active_result_20967_alt_20985_stored_21006, _G_T_20972, __G_T_20979_stored_20980, weight, G, _G_stored_20975, __G_T_20972_stored_20974, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_20982, _push_pull_cost_20983, _push_pull_condition_20984)
                ___active_result_20967_alt_20985_stored_21006 = glam_release!(___active_result_20967_alt_20985_stored_21006, glam_args)
                _push_pull_cost_20982 = glam_release!(_push_pull_cost_20982, glam_args)
                _push_pull_cost_20983 = glam_release!(_push_pull_cost_20983, glam_args)
                if _push_pull_condition_20984[]
                    _push_pull_condition_20984 = glam_release!(_push_pull_condition_20984, glam_args)
                    _new_rank_new_20964 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_20967_alt_20985, 0), ))
                    _short_circuit_23530 = Finch.ShortCircuitScalar{0.0, Float64}()
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _new_rank_new_20964, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_4a8c64f3978749aaaf8be72bd59f8a3d(__active_result_20967_alt_20985, _G_T_20972, weight, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_in_dense_20987, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_20964, _short_circuit_23530, finch_size(__active_result_20967_alt_20985, 0), finch_size(_G_T_20972, 1))
                    _short_circuit_23530 = glam_release!(_short_circuit_23530, glam_args)
                    weight = glam_release!(weight, glam_args)
                else
                    _push_pull_condition_20984 = glam_release!(_push_pull_condition_20984, glam_args)
                    _new_rank_new_20964 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_20967_alt_20985, 0), ))
                    (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _new_rank_new_20964, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_f1d2b065fa3c4e3db6a2330e6bd37711(__active_result_20967_alt_20985, G, weight, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_last_20963, _weight_prev_20961, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_20964, finch_size(__active_result_20967_alt_20985, 0), finch_size(G, 0))
                    weight = glam_release!(weight, glam_args)
                end
                _new_rank_merged_20965 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_20967_alt_20985, 0), ))
                (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _new_rank_merged_20965, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_496727793eab48ce8c8bd3bcfbc37ccd(__active_result_20967_alt_20985, _new_rank_new_20964, _new_rank_last_20963, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_20965, finch_size(__active_result_20967_alt_20985, 0))
                _new_rank_last_20963 = glam_release!(_new_rank_last_20963, glam_args)
                _new_rank_new_20964 = glam_release!(_new_rank_new_20964, glam_args)
            end
            _new_rank_last_20963 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_20965, 0), ))
            _new_rank_20953 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_20965, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_20960 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _condition_20960, _new_rank_20953, _new_rank_last_20963, _weight_prev_20961, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_ac53424f0dd649358361c8c0804e3244(_new_rank_merged_20965, teleport, rank, iter, max_iter, tolerance, __G_T_20972_stored_20974, __G_T_20979_stored_20980, __active_20962_alt_20999, __active_20962_in_dense_21001, __active_result_20967_alt_20985, __active_result_20967_in_dense_20987, _G_T_20972, _G_stored_20975, _active_20962, _active_result_20967, _weight_prev_20961, G, degree, _new_rank_last_20963, _new_rank_20953, rank_diff, _condition_20960, finch_size(_new_rank_merged_20965, 0), finch_size(rank, 0), finch_size(_new_rank_20953, 0))
            _new_rank_merged_20965 = glam_release!(_new_rank_merged_20965, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
        end
        _condition_20960 = glam_release!(_condition_20960, glam_args)
        __active_result_20967_in_alt_20998 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_20962_in_dense_21001, __active_result_20967_in_alt_20998, rank, ) = kernel_6760efee376c44d9aa6a60a64f69b430(__active_result_20967_in_dense_20987, __active_20962_in_dense_21001, rank, __active_result_20967_in_alt_20998)
        __G_T_20972_stored_20974 = glam_release!(__G_T_20972_stored_20974, glam_args)
        __G_T_20979_stored_20980 = glam_release!(__G_T_20979_stored_20980, glam_args)
        __active_20962_alt_20999 = glam_release!(__active_20962_alt_20999, glam_args)
        __active_result_20967_alt_20985 = glam_release!(__active_result_20967_alt_20985, glam_args)
        __active_result_20967_in_dense_20987 = glam_release!(__active_result_20967_in_dense_20987, glam_args)
        _G_T_20972 = glam_release!(_G_T_20972, glam_args)
        _G_stored_20975 = glam_release!(_G_stored_20975, glam_args)
        _active_20962 = glam_release!(_active_20962, glam_args)
        _active_result_20967 = glam_release!(_active_result_20967, glam_args)
        _new_rank_20953 = glam_release!(_new_rank_20953, glam_args)
        _new_rank_last_20963 = glam_release!(_new_rank_last_20963, glam_args)
        _weight_prev_20961 = glam_release!(_weight_prev_20961, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_20967_in_alt_20998[]
            __active_result_20967_in_alt_20998 = glam_release!(__active_result_20967_in_alt_20998, glam_args)
        else
            __active_result_20967_in_alt_20998 = glam_release!(__active_result_20967_in_alt_20998, glam_args)
        end
        __active_20962_in_alt_21005 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_20962_in_alt_21005, rank, ) = kernel_aaca4f1f37754e72a747258af54dfe66(__active_20962_in_dense_21001, rank, __active_20962_in_alt_21005)
        __active_20962_in_dense_21001 = glam_release!(__active_20962_in_dense_21001, glam_args)
        if __active_20962_in_alt_21005[]
            __active_20962_in_alt_21005 = glam_release!(__active_20962_in_alt_21005, glam_args)
        else
            __active_20962_in_alt_21005 = glam_release!(__active_20962_in_alt_21005, glam_args)
        end
        break
    end
    _condition_20960 = glam_release!(_condition_20960, glam_args)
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
