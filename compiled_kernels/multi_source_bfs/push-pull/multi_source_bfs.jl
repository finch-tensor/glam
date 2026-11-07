module Glam_multi_source_bfs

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#8000 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8001 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8000, #init_arg#8001, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_ff94246209af4330a5c1c38656fbc3c2(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#8002 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8003 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8002, #init_arg#8003, G, S, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_99a9dbe343f84b0ca5943994cf73a0ac(v0,v1,v2,v3,v4)
        v3[] := finch_size(v0,0)
        v4[] := finch_size(v1,0)
        return v3,v4,v1,v0,v2
    end
end)

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8004 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8005 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8004, #init_arg#8005, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = 1
        v10 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_3b162ef2f8e34f359e79f58aff3c4079(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v17,v18)
        v4 .= false
        for v19 = 1:v9
            for v20 = 1:v10
                if !isequal(v0[v20,v19],false)
                    v4[v20,v19] <<Finch.initwrite(false)>>= v0[v20,v19]
                end
            end
        end
        v5[] := 1
        v6 .= false
        for v21 = 1:v17
            for v22 = 1:v18
                v6[] |= v4[v22,v21]
            end
        end
        v7[] := finch_size(v4,0)
        v8[] := finch_size(v4,1)
        return v7,v8,v1,v4,v2,v5,v6,v3
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #init_arg#8019 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8020 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#8010_stored#8013, #G_T#8010, #G_stored#8014, #frontier#7997, #init_arg#8019, #init_arg#8020, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_464769910d9640749927c2544baca2b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v1,v2,v3,v4,v10,v11,v5,v0,v6,v7,v8,v9
    end
end)

# block kernel 4
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#8021 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8028 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8029 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#8010_stored#8013, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_in_dense#8021, #init_arg#8028, #init_arg#8029, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_c4608cf6058643938490dd9edbbc5947(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11[] := false
        v12[] := finch_size(v0,0)
        v13[] := finch_size(v0,1)
        return v1,v2,v3,v4,v5,v11,v12,v13,v6,v7,v8,v9,v10,v0
    end
end)

# block kernel 5
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8021 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8044 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8045 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#8010_stored#8013, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_in_dense#8021, #init_arg#8044, #init_arg#8045, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_400ebfee680748b4ba97bd4b224fc94d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13[] := false
        v14[] := finch_size(v0,0)
        v15[] := finch_size(v0,1)
        return v1,v2,v3,v0,v4,v5,v14,v15,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 6
# arguments: ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8021 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_in_dense#8021, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0cdeef05241645d7a9f6ab4efb5e04fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := false
        return v0,v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 7
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_9e9c0529ff584730ba7288ded595b383(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16)
        for v31 = 1:v15
            for v32 = 1:v16
                v0[v32,v31] |= (v1[v32,v31] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v0,v2,v12
    end
end)

# block kernel 8
# arguments: #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#8031 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_use_dense#8031, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_56dd316311924ae085db48ecd987e371(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16)
        for v31 = 1:v15
            for v32 = 1:v16
                v0[v32,v31] |= v1[v32,v31]
            end
        end
        v12[] := true
        return v2,v3,v4,v5,v6,v1,v0,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 9
# arguments: #visited_stored#8032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_stored#8033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_est#8034 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_use_dense#8031 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_use_dense#8031, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ac58a02b8e124553856fff87f7bb187b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((v0[] * v1[]) + (max(finch_size(v2,0),1) * max(finch_size(v2,1),1))),(finch_size(v3,0) * finch_size(v3,1)))
        v15[] := (v14[] > (0.1 * (finch_size(v3,0) * finch_size(v3,1))))
        return v4,v5,v6,v7,v8,v2,v3,v15,v9,v10,v11,v12,v13
    end
end)

# block kernel 10
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#8031 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_use_dense#8031, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_ebed27d624c74d06934325bb9dd62f6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                v12[v32,v31] <<Finch.initwrite(false)>>= Finch.or(v0[v32,v31],v1[v32,v31])
            end
        end
        return v2,v3,v4,v5,v6,v1,v12,v7,v8,v9,v10,v11,v0
    end
end)

# block kernel 11
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_4f6eef065a9b4832ad65877d8d6982a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v1[v31,v30],false)
                    v0[v31,v30] |= v1[v31,v30]
                end
            end
        end
        return v2,v3,v4,v5,v6,v1,v7,v8,v9,v10,v11,v0
    end
end)

# block kernel 12
# arguments: #visited_stored#8035 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#8031 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_use_dense#8031, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6c1f2838b47a446da9a8bc832e12d452(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v13,v9,v10,v11,v12,v1
    end
end)

# block kernel 13
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#8031 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_use_dense#8031, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_ce2b81331747405bab56044dab814646(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                v12[v32,v31] <<Finch.initwrite(false)>>= v0[v32,v31]
            end
        end
        return v1,v2,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11,v0
    end
end)

# block kernel 14
# arguments: #visited_use_dense#8031 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, #visited_use_dense#8031, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9c6d64e71b794f12a585357292b9aea5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v13,v0,v8,v9,v10,v11,v12
    end
end)

# block kernel 15
# arguments: #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#8015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8017 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #push_pull_condition#8017, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dbabf960fa9341cca68ead6ffe29fea6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15[] := ((max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],v4[]),1))
        v16[] := ((max(min(finch_size(v0,0),v1[]),1) * max(min(v3[],finch_size(v5,0)),1)) * max(min(finch_size(v0,1),v6[]),1))
        v17[] := (v15[] <= v16[])
        return v4,v7,v2,v6,v8,v9,v17,v0,v10,v5,v11,v12,v13,v14
    end
end)

# block kernel 16
# arguments: #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8048 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_est#8049 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8047 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8047, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a621edb1b24948f280a731e71e8c8b68(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(finch_size(v1,1),v3[]),1)),(finch_size(v4,0) * finch_size(v4,1)))
        v15[] := (v14[] > (0.1 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v4,v15,v2,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 17
# arguments: #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8047 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#8845 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8047, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_ffc3b0f815854c2eb412585793eae6b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= false
        for v33 = 1:v15
            for v34 = 1:v17
                if isequal(v2[v34,v33],false)
                    v14 .= false
                    for v35 = 1:v16
                        v14[] |= Finch.and(Finch.and(v0[v35,v33],v1[v35,v34]),!(v2[v34,v33]))
                    end
                    v13[v34,v33] |= v14[]
                end
            end
        end
        return v3,v13,v4,v1,v5,v6,v0,v2,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 18
# arguments: #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#8897 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.ShortCircuitScalar{false, Bool}()
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_d3b0743db9d949999dc57e2bfe30212c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= false
        for v32 = 1:v14
            for v33 = 1:v16
                if isequal(v2[v33,v32],false)
                    v13 .= false
                    for v34 = 1:v15
                        v13[] |= Finch.and(Finch.and(v0[v34,v32],v1[v34,v33]),!(v2[v33,v32]))
                    end
                    if !isequal(v13[],false)
                        v12[v33,v32] |= v13[]
                    end
                end
            end
        end
        return v3,v4,v1,v5,v12,v0,v2,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 19
# arguments: ##frontier#7997_stored#8050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_use_dense#8047 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8047, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9f49d235c62c4aa49948520e04faa19d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v14,v4,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 20
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8047 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8047, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_a6808f68b28d4559a9ced17555c5b974(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v32 = 1:v14
            for v33 = 1:v15
                v13[v33,v32] <<Finch.initwrite(false)>>= v0[v33,v32]
            end
        end
        return v1,v13,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 21
# arguments: ##frontier#7997_use_dense#8047 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c268268a72344d2e987cc9bc637ae81c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 22
# arguments: #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_est#8053 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8051 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8051, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f3e493c0d74f48b6a162db9c4b7f5b74(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v1,1),finch_size(v2,0)),1)) * max(min(finch_size(v0,1),v3[]),1)),(finch_size(v4,0) * finch_size(v4,1)))
        v15[] := (v14[] > (0.1 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v4,v15,v6,v7,v8,v1,v0,v9,v2,v10,v11,v12,v13
    end
end)

# block kernel 23
# arguments: #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8051 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8051, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_88d2ad61f46d4d20be507a6395c9af45(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],false)
                    for v34 = 1:v17
                        v13[v34,v32] |= Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),!(v2[v34,v32]))
                    end
                end
            end
        end
        return v3,v13,v4,v5,v6,v7,v0,v2,v8,v1,v9,v10,v11,v12
    end
end)

# block kernel 24
# arguments: #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8d1dabe308764447bc55679ac97613e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                if !isequal(v0[v32,v31],false)
                    for v33 = 1:v16
                        if !isequal(Finch.and(Finch.and(v0[v32,v31],v1[v33,v32]),!(v2[v33,v31])),false)
                            v12[v33,v31] |= Finch.and(Finch.and(v0[v32,v31],v1[v33,v32]),!(v2[v33,v31]))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v12,v0,v2,v7,v1,v8,v9,v10,v11
    end
end)

# block kernel 25
# arguments: ##frontier#7997_stored#8054 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_use_dense#8051 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8051, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_9f49d235c62c4aa49948520e04faa19d

# block kernel 26
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8051 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8051, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_a6808f68b28d4559a9ced17555c5b974

# block kernel 27
# arguments: ##frontier#7997_use_dense#8051 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_c268268a72344d2e987cc9bc637ae81c

# block kernel 28
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_stored#8087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#8015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8017 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #push_pull_condition#8017, #visited_alt#8027, #visited_in_dense#8030, #visited_stored#8087, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_56d7aa257cae47b29d00ba47138a33ee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16[] := ((max(min(finch_size(v0,0),v1[]),1) * max(min((finch_size(v0,1) - v2[]),finch_size(v3,0)),1)) * max(min(v4[],v5[]),1))
        v17[] := ((max(min(finch_size(v0,0),v1[]),1) * max(min(v4[],finch_size(v6,0)),1)) * max(min((finch_size(v0,1) - v2[]),v7[]),1))
        v18[] := (v16[] <= v17[])
        return v5,v8,v3,v7,v9,v10,v18,v11,v12,v2,v6,v13,v14,v15,v0
    end
end)

# block kernel 29
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_stored#8087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7997_est#8057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8055 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8055, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b7dd4f28f06b40e08ce7ed013a8b6295(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min((finch_size(v0,1) - v2[]),finch_size(v3,0)),1)) * max(min(finch_size(v1,1),v4[]),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v16[] := (v15[] > (0.1 * (finch_size(v5,0) * finch_size(v5,1))))
        return v6,v5,v16,v3,v7,v8,v1,v9,v10,v11,v12,v13,v14,v0
    end
end)

# block kernel 30
# arguments: #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8055 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#9489 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8055, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_88554973628d43e5b09977663b2d9751(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= false
        for v33 = 1:v15
            for v34 = 1:v17
                if isequal(v2[v34,v33],false)
                    v14 .= false
                    for v35 = 1:v16
                        v14[] |= Finch.and(Finch.and(v0[v35,v33],v1[v35,v34]),!(v2[v34,v33]))
                    end
                    v13[v34,v33] |= v14[]
                end
            end
        end
        return v3,v13,v4,v1,v5,v6,v0,v7,v8,v9,v10,v11,v12,v2
    end
end)

# block kernel 31
# arguments: #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#9541 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.ShortCircuitScalar{false, Bool}()
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_090e6b0e70c24d4e816151cf0bef07ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= false
        for v32 = 1:v14
            for v33 = 1:v16
                if isequal(v2[v33,v32],false)
                    v13 .= false
                    for v34 = 1:v15
                        v13[] |= Finch.and(Finch.and(v0[v34,v32],v1[v34,v33]),!(v2[v33,v32]))
                    end
                    if !isequal(v13[],false)
                        v12[v33,v32] |= v13[]
                    end
                end
            end
        end
        return v3,v4,v1,v5,v12,v0,v6,v7,v8,v9,v10,v11,v2
    end
end)

# block kernel 32
# arguments: ##frontier#7997_stored#8058 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_use_dense#8055 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8055, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_9f49d235c62c4aa49948520e04faa19d

# block kernel 33
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8055 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8055, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_a6808f68b28d4559a9ced17555c5b974

# block kernel 34
# arguments: ##frontier#7997_use_dense#8055 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_c268268a72344d2e987cc9bc637ae81c

# block kernel 35
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_stored#8087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8060 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7997_est#8061 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8059 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8059, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9fae439690dd46e7bfd09cb45170fe93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v1,1),finch_size(v2,0)),1)) * max(min((finch_size(v0,1) - v3[]),v4[]),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v16[] := (v15[] > (0.1 * (finch_size(v5,0) * finch_size(v5,1))))
        return v6,v5,v16,v7,v8,v9,v1,v10,v11,v2,v12,v13,v14,v0
    end
end)

# block kernel 36
# arguments: #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8059 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8059, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_187185218a5b4ce38ad156d58956a255(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],false)
                    for v34 = 1:v17
                        v13[v34,v32] |= Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),!(v2[Finch.follow(v34),v32]))
                    end
                end
            end
        end
        return v3,v13,v4,v5,v6,v7,v0,v8,v9,v1,v10,v11,v12,v2
    end
end)

# block kernel 37
# arguments: #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_961bab95b6954390a8a548ae1cf5346b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                if !isequal(v0[v32,v31],false)
                    for v33 = 1:v16
                        if !isequal(Finch.and(Finch.and(v0[v32,v31],v1[v33,v32]),!(v2[Finch.follow(v33),v31])),false)
                            v12[v33,v31] |= Finch.and(Finch.and(v0[v32,v31],v1[v33,v32]),!(v2[Finch.follow(v33),v31]))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v12,v0,v7,v8,v1,v9,v10,v11,v2
    end
end)

# block kernel 38
# arguments: ##frontier#7997_stored#8062 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_use_dense#8059 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8059, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_9f49d235c62c4aa49948520e04faa19d

# block kernel 39
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8059 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8059, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_a6808f68b28d4559a9ced17555c5b974

# block kernel 40
# arguments: ##frontier#7997_use_dense#8059 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_c268268a72344d2e987cc9bc637ae81c

# block kernel 41
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_faad66a049dc4289bc72042c0c62438f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16)
        for v31 = 1:v15
            for v32 = 1:v16
                v0[v32,v31] |= (v1[v32,v31] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v0,v2,v12
    end
end)

# block kernel 42
# arguments: #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#8036 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_use_dense#8036, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_d9fb60b4f0f44fe4b648e1eaf7c94662(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16)
        for v31 = 1:v15
            for v32 = 1:v16
                v0[v32,v31] |= v1[v32,v31]
            end
        end
        v12[] := true
        return v2,v3,v4,v5,v6,v7,v0,v12,v8,v1,v9,v10,v11
    end
end)

# block kernel 43
# arguments: #visited_stored#8039 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_stored#8040 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#8037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#8038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_est#8041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_use_dense#8036 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_use_dense#8036, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aa9c1f5411fc41b3a26382a20b69be8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(((v0[] * v1[]) + (max(v2[],1) * max(v3[],1))),(finch_size(v4,0) * finch_size(v4,1)))
        v17[] := (v16[] > (0.1 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v6,v7,v8,v9,v10,v4,v17,v11,v12,v13,v14,v15
    end
end)

# block kernel 44
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#8036 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_use_dense#8036, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_99de85c44f844c8f8076a7e6a5c5c9ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                v12[v32,v31] <<Finch.initwrite(false)>>= Finch.or(v0[v32,v31],v1[v32,v31])
            end
        end
        return v2,v3,v4,v5,v6,v7,v12,v8,v9,v1,v10,v11,v0
    end
end)

# block kernel 45
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_dd0b5fc125c34984b0193f713817b020(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v1[v31,v30],false)
                    v0[v31,v30] |= v1[v31,v30]
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v0
    end
end)

# block kernel 46
# arguments: #visited_stored#8042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#8036 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_use_dense#8036, G, frontier, level, level_idx, visited
# reuses kernel_6c1f2838b47a446da9a8bc832e12d452

# block kernel 47
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#8036 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_use_dense#8036, G, frontier, level, level_idx, visited
# reuses kernel_ce2b81331747405bab56044dab814646

# block kernel 48
# arguments: #visited_use_dense#8036 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, #visited_use_dense#8036, G, frontier, level, level_idx, visited
# reuses kernel_9c6d64e71b794f12a585357292b9aea5

# block kernel 49
# arguments: #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#8015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8017 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #push_pull_condition#8017, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_dbabf960fa9341cca68ead6ffe29fea6

# block kernel 50
# arguments: #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8064 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8065 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8010_stored#8066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_est#8067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8063 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8063, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6b66da2fb5514f5aac1e2ef1a73c1a52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(((max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],v4[]),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v17[] := (v16[] > (0.1 * (finch_size(v5,0) * finch_size(v5,1))))
        return v6,v5,v17,v2,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8063 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10463 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8063, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_123aa402889541cd90cef697c5f1e6e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= false
        for v33 = 1:v15
            for v34 = 1:v17
                if isequal(v2[v34,v33],false)
                    v14 .= false
                    for v35 = 1:v16
                        v14[] |= Finch.and(Finch.and(v0[Finch.follow(v35),v33],v1[v35,v34]),!(v2[v34,v33]))
                    end
                    v13[v34,v33] |= v14[]
                end
            end
        end
        return v3,v13,v4,v1,v5,v6,v7,v2,v8,v9,v0,v10,v11,v12
    end
end)

# block kernel 52
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10515 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.ShortCircuitScalar{false, Bool}()
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_11d897f3c2494549aea5bedf0f47a2f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= false
        for v32 = 1:v14
            for v33 = 1:v16
                if isequal(v2[v33,v32],false)
                    v13 .= false
                    for v34 = 1:v15
                        v13[] |= Finch.and(Finch.and(v0[Finch.follow(v34),v32],v1[v34,v33]),!(v2[v33,v32]))
                    end
                    if !isequal(v13[],false)
                        v12[v33,v32] |= v13[]
                    end
                end
            end
        end
        return v3,v4,v1,v5,v12,v6,v2,v7,v8,v0,v9,v10,v11
    end
end)

# block kernel 53
# arguments: ##frontier#7997_stored#8068 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_use_dense#8063 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8063, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_9f49d235c62c4aa49948520e04faa19d

# block kernel 54
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8063 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8063, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_a6808f68b28d4559a9ced17555c5b974

# block kernel 55
# arguments: ##frontier#7997_use_dense#8063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_c268268a72344d2e987cc9bc637ae81c

# block kernel 56
# arguments: #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8070 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#8071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_est#8073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8069 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8069, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7f81ed318ca54083a416740a59cbb5c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(((max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(finch_size(v0,1),v4[]),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v17[] := (v16[] > (0.1 * (finch_size(v5,0) * finch_size(v5,1))))
        return v6,v5,v17,v7,v8,v9,v10,v0,v11,v3,v12,v13,v14,v15
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8069 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8069, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_b51f093daf314ec9861ea4e19c8560c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],false)
                    for v34 = 1:v17
                        v13[v34,v32] |= Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),!(v2[v34,v32]))
                    end
                end
            end
        end
        return v3,v13,v4,v5,v6,v7,v8,v2,v9,v1,v0,v10,v11,v12
    end
end)

# block kernel 58
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_4a522ecaf5cd4d32b5c7bcd8707ff59a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                if !isequal(v0[v32,v31],false)
                    for v33 = 1:v16
                        if !isequal(Finch.and(Finch.and(v0[v32,v31],v1[v33,v32]),!(v2[v33,v31])),false)
                            v12[v33,v31] |= Finch.and(Finch.and(v0[v32,v31],v1[v33,v32]),!(v2[v33,v31]))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v12,v7,v2,v8,v1,v0,v9,v10,v11
    end
end)

# block kernel 59
# arguments: ##frontier#7997_stored#8074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_use_dense#8069 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8069, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_9f49d235c62c4aa49948520e04faa19d

# block kernel 60
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8069 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8069, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_a6808f68b28d4559a9ced17555c5b974

# block kernel 61
# arguments: ##frontier#7997_use_dense#8069 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_c268268a72344d2e987cc9bc637ae81c

# block kernel 62
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_stored#8088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#8015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8017 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #push_pull_condition#8017, #visited_alt#8027, #visited_in_dense#8030, #visited_stored#8088, G, frontier, level, level_idx, visited
# reuses kernel_56d7aa257cae47b29d00ba47138a33ee

# block kernel 63
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_stored#8088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8010_stored#8078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7997_est#8079 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8075 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8075, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_611dd55c53fa415cbd89f2438290116e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(min(finch_size(v0,0),v1[]),1) * max(min((finch_size(v0,1) - v2[]),finch_size(v3,0)),1)) * max(min(v4[],v5[]),1)),(finch_size(v6,0) * finch_size(v6,1)))
        v18[] := (v17[] > (0.1 * (finch_size(v6,0) * finch_size(v6,1))))
        return v7,v6,v18,v3,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 64
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8075 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#11115 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8075, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_5ab5bf08a6314819bec12d349b6e92d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= false
        for v33 = 1:v15
            for v34 = 1:v17
                if isequal(v2[v34,v33],false)
                    v14 .= false
                    for v35 = 1:v16
                        v14[] |= Finch.and(Finch.and(v0[Finch.follow(v35),v33],v1[v35,v34]),!(v2[v34,v33]))
                    end
                    v13[v34,v33] |= v14[]
                end
            end
        end
        return v3,v13,v4,v1,v5,v6,v7,v8,v9,v10,v0,v11,v12,v2
    end
end)

# block kernel 65
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#11167 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.ShortCircuitScalar{false, Bool}()
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_93d4f4d52d174174909b7bb175b3d6e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= false
        for v32 = 1:v14
            for v33 = 1:v16
                if isequal(v2[v33,v32],false)
                    v13 .= false
                    for v34 = 1:v15
                        v13[] |= Finch.and(Finch.and(v0[Finch.follow(v34),v32],v1[v34,v33]),!(v2[v33,v32]))
                    end
                    if !isequal(v13[],false)
                        v12[v33,v32] |= v13[]
                    end
                end
            end
        end
        return v3,v4,v1,v5,v12,v6,v7,v8,v9,v0,v10,v11,v2
    end
end)

# block kernel 66
# arguments: ##frontier#7997_stored#8080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_use_dense#8075 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8075, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_9f49d235c62c4aa49948520e04faa19d

# block kernel 67
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8075 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8075, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_a6808f68b28d4559a9ced17555c5b974

# block kernel 68
# arguments: ##frontier#7997_use_dense#8075 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_c268268a72344d2e987cc9bc637ae81c

# block kernel 69
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#8083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_stored#8088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7997_est#8085 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8081 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8081, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ededba38c4164d17bc3ffa19585fdcd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min((finch_size(v0,1) - v4[]),v5[]),1)),(finch_size(v6,0) * finch_size(v6,1)))
        v18[] := (v17[] > (0.1 * (finch_size(v6,0) * finch_size(v6,1))))
        return v7,v6,v18,v8,v9,v10,v11,v12,v13,v3,v14,v15,v16,v0
    end
end)

# block kernel 70
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8081 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8081, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_05841f70af5247508a8e4140fa290665(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],false)
                    for v34 = 1:v17
                        v13[v34,v32] |= Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),!(v2[Finch.follow(v34),v32]))
                    end
                end
            end
        end
        return v3,v13,v4,v5,v6,v7,v8,v9,v10,v1,v0,v11,v12,v2
    end
end)

# block kernel 71
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_ada76c5a6caa44d5b53dcd1a817ae49f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                if !isequal(v0[v32,v31],false)
                    for v33 = 1:v16
                        if !isequal(Finch.and(Finch.and(v0[v32,v31],v1[v33,v32]),!(v2[Finch.follow(v33),v31])),false)
                            v12[v33,v31] |= Finch.and(Finch.and(v0[v32,v31],v1[v33,v32]),!(v2[Finch.follow(v33),v31]))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v12,v7,v8,v9,v1,v0,v10,v11,v2
    end
end)

# block kernel 72
# arguments: ##frontier#7997_stored#8086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_use_dense#8081 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8081, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_9f49d235c62c4aa49948520e04faa19d

# block kernel 73
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_use_dense#8081 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_use_dense#8081, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_a6808f68b28d4559a9ced17555c5b974

# block kernel 74
# arguments: ##frontier#7997_use_dense#8081 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_c268268a72344d2e987cc9bc637ae81c

# block kernel 75
# arguments: ##frontier#7997_stored#8023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_stored#8024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_est#8025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8022 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_use_dense#8022, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_961a7e9020ea4d2192d701fb7a397939(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((max(v0[],1) * max(v1[],1)),(finch_size(v2,0) * finch_size(v2,1)))
        v17[] := (v16[] > (0.1 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v8,v2,v17,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 76
# arguments: ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8022 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_use_dense#8022, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_626c286ba53740b182b1bb20adf5df6d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v33 = 1:v15
            for v34 = 1:v16
                v14[v34,v33] <<Finch.initwrite(false)>>= v0[v34,v33]
            end
        end
        return v1,v0,v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 77
# arguments: ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_05c1ddceaa2f4a6ba6b2096dba51ad0c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],false)
                    v13[v33,v32] <<Finch.initwrite(false)>>= v0[v33,v32]
                end
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v13,v10,v11,v12
    end
end)

# block kernel 78
# arguments: #frontier_stored#8026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8022 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_use_dense#8022, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d7e5d69023084062853cdc1b2268f2e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v1,v12,v13,v14
    end
end)

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8022 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_use_dense#8022, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_74b032e1378e40308303ded1afc261c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v33 = 1:v15
            for v34 = 1:v16
                v14[v34,v33] <<Finch.initwrite(false)>>= v0[v34,v33]
            end
        end
        return v1,v2,v3,v4,v5,v6,v14,v7,v8,v9,v10,v0,v11,v12,v13
    end
end)

# block kernel 80
# arguments: ##frontier#7997_stored#8023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_stored#8024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_est#8025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8022 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_use_dense#8022, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_961a7e9020ea4d2192d701fb7a397939

# block kernel 81
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8022 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_use_dense#8022, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_341fa3df22404635bcfd346fedc8a594(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v33 = 1:v15
            for v34 = 1:v16
                v14[v34,v33] <<Finch.initwrite(false)>>= v0[v34,v33]
            end
        end
        return v1,v2,v3,v4,v5,v0,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 82
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_2da7f3cedb0b4efda7b4057580fa0dd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],false)
                    v13[v33,v32] <<Finch.initwrite(false)>>= v0[v33,v32]
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v13,v10,v11,v12
    end
end)

# block kernel 83
# arguments: #frontier_stored#8026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8022 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_use_dense#8022, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_d7e5d69023084062853cdc1b2268f2e1

# block kernel 84
# arguments: #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8022 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_use_dense#8022, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
# reuses kernel_341fa3df22404635bcfd346fedc8a594

# block kernel 85
# arguments: #frontier_use_dense#8022 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8021 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_in_dense#8021, #frontier_use_dense#8022, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_981336f1d56c4588a1a0a4bb2888b439(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v15,v0,v9,v10,v11,v12,v13,v1,v14
    end
end)

# block kernel 86
# arguments: #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8021 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_in_dense#8021, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_fbf1e37db8b2478c8090dc6cc1d6f9eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v34 = 1:v16
            for v35 = 1:v17
                v15[] |= v0[v35,v34]
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v15,v14
    end
end)

# block kernel 87
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8010_stored#8013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7997_alt#8043 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7997_in_dense#8046 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8010 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7997 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8018 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8021 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8027 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8030 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8010_stored#8013, ##frontier#7997_alt#8043, ##frontier#7997_in_dense#8046, #G_T#8010, #G_stored#8014, #frontier#7997, #frontier_alt#8018, #frontier_in_dense#8021, #visited_alt#8027, #visited_in_dense#8030, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_2ce45e0925084b2ea2abdd7ec45005ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v34 = 1:v16
            for v35 = 1:v17
                v15[] |= v0[v35,v34]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v15,v14
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_bfs(G, S)
    local _init_arg_8000, _init_arg_8001, level, _init_arg_8002, _init_arg_8003, visited, frontier, level_idx, nonempty, _init_arg_8004, _init_arg_8005, _frontier_7997, _G_T_8010, _G_stored_8014, __G_T_8010_stored_8013, _init_arg_8019, _init_arg_8020, _frontier_alt_8018, _frontier_in_dense_8021, _init_arg_8028, _init_arg_8029, _visited_alt_8027, _visited_in_dense_8030, _init_arg_8044, _init_arg_8045, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _visited_use_dense_8031, _visited_stored_8032, _visited_stored_8033, _visited_est_8034, _visited_stored_8035, _frontier_stored_8011, _frontier_stored_8012, _push_pull_cost_8015, _push_pull_cost_8016, _push_pull_condition_8017, __G_T_8010_stored_8048, __frontier_7997_est_8049, __frontier_7997_use_dense_8047, _short_circuit_8845, _short_circuit_8897, __frontier_7997_stored_8050, _G_stored_8052, __frontier_7997_est_8053, __frontier_7997_use_dense_8051, __frontier_7997_stored_8054, _visited_stored_8087, __G_T_8010_stored_8056, __frontier_7997_est_8057, __frontier_7997_use_dense_8055, _short_circuit_9489, _short_circuit_9541, __frontier_7997_stored_8058, _G_stored_8060, __frontier_7997_est_8061, __frontier_7997_use_dense_8059, __frontier_7997_stored_8062, _visited_use_dense_8036, _frontier_stored_8037, _frontier_stored_8038, _visited_stored_8039, _visited_stored_8040, _visited_est_8041, _visited_stored_8042, _frontier_stored_8064, _frontier_stored_8065, __G_T_8010_stored_8066, __frontier_7997_est_8067, __frontier_7997_use_dense_8063, _short_circuit_10463, _short_circuit_10515, __frontier_7997_stored_8068, _frontier_stored_8070, _frontier_stored_8071, _G_stored_8072, __frontier_7997_est_8073, __frontier_7997_use_dense_8069, __frontier_7997_stored_8074, _visited_stored_8088, _frontier_stored_8076, _frontier_stored_8077, __G_T_8010_stored_8078, __frontier_7997_est_8079, __frontier_7997_use_dense_8075, _short_circuit_11115, _short_circuit_11167, __frontier_7997_stored_8080, _frontier_stored_8082, _frontier_stored_8083, _G_stored_8084, __frontier_7997_est_8085, __frontier_7997_use_dense_8081, __frontier_7997_stored_8086, __frontier_7997_stored_8023, __frontier_7997_stored_8024, _frontier_est_8025, _frontier_use_dense_8022, _frontier_stored_8026
    glam_args = (G, S, )
    _init_arg_8000 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8001 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8000, _init_arg_8001, G, S, ) = kernel_ff94246209af4330a5c1c38656fbc3c2(S, G, _init_arg_8000, _init_arg_8001)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_8000[]) * Int(_init_arg_8001[]))), Int(_init_arg_8001[])), Int(_init_arg_8000[])))
    _init_arg_8000 = glam_release!(_init_arg_8000, glam_args)
    _init_arg_8001 = glam_release!(_init_arg_8001, glam_args)
    _init_arg_8002 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8003 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8002, _init_arg_8003, G, S, level, ) = kernel_99a9dbe343f84b0ca5943994cf73a0ac(S, G, level, _init_arg_8002, _init_arg_8003)
    visited = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8002[]) * Int(_init_arg_8003[]))), Int(_init_arg_8003[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8002[]) + 1)), zeros(Bool, Int(_init_arg_8002[]) * Int(_init_arg_8003[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8002[])))
    _init_arg_8002 = glam_release!(_init_arg_8002, glam_args)
    _init_arg_8003 = glam_release!(_init_arg_8003, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8004 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8005 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8004, _init_arg_8005, G, frontier, level, level_idx, nonempty, visited, ) = kernel_3b162ef2f8e34f359e79f58aff3c4079(S, G, level, visited, frontier, level_idx, nonempty, _init_arg_8004, _init_arg_8005, finch_size(S, 0), finch_size(S, 1), finch_size(frontier, 0), finch_size(frontier, 1))
    _frontier_7997 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8004[]) * Int(_init_arg_8005[]))), Int(_init_arg_8005[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8004[]) + 1)), zeros(Bool, Int(_init_arg_8004[]) * Int(_init_arg_8005[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8004[])))
    _init_arg_8004 = glam_release!(_init_arg_8004, glam_args)
    _init_arg_8005 = glam_release!(_init_arg_8005, glam_args)
    _G_T_8010 = glam_transpose(G, (1, 0,))
    _G_stored_8014 = glam_dimension_size(G, 1)
    __G_T_8010_stored_8013 = glam_dimension_size(_G_T_8010, 1)
    _init_arg_8019 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8020 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_8010_stored_8013, _G_T_8010, _G_stored_8014, _frontier_7997, _init_arg_8019, _init_arg_8020, G, frontier, level, level_idx, nonempty, visited, ) = kernel_464769910d9640749927c2544baca2b0(frontier, __G_T_8010_stored_8013, _G_T_8010, _G_stored_8014, _frontier_7997, G, level, level_idx, nonempty, visited, _init_arg_8019, _init_arg_8020)
    _frontier_alt_8018 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8019[]) * Int(_init_arg_8020[]))), Int(_init_arg_8020[])), Int(_init_arg_8019[])))
    _init_arg_8019 = glam_release!(_init_arg_8019, glam_args)
    _init_arg_8020 = glam_release!(_init_arg_8020, glam_args)
    _frontier_in_dense_8021 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8028 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8029 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_8010_stored_8013, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_in_dense_8021, _init_arg_8028, _init_arg_8029, G, frontier, level, level_idx, nonempty, visited, ) = kernel_c4608cf6058643938490dd9edbbc5947(visited, __G_T_8010_stored_8013, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, G, frontier, level, level_idx, nonempty, _frontier_in_dense_8021, _init_arg_8028, _init_arg_8029)
    _visited_alt_8027 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8028[]) * Int(_init_arg_8029[]))), Int(_init_arg_8029[])), Int(_init_arg_8028[])))
    _init_arg_8028 = glam_release!(_init_arg_8028, glam_args)
    _init_arg_8029 = glam_release!(_init_arg_8029, glam_args)
    _visited_in_dense_8030 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8044 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8045 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_8010_stored_8013, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_in_dense_8021, _init_arg_8044, _init_arg_8045, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, nonempty, visited, ) = kernel_400ebfee680748b4ba97bd4b224fc94d(_frontier_7997, __G_T_8010_stored_8013, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _frontier_in_dense_8021, _visited_alt_8027, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_8030, _init_arg_8044, _init_arg_8045)
    __frontier_7997_alt_8043 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8044[]) * Int(_init_arg_8045[]))), Int(_init_arg_8045[])), Int(_init_arg_8044[])))
    _init_arg_8044 = glam_release!(_init_arg_8044, glam_args)
    _init_arg_8045 = glam_release!(_init_arg_8045, glam_args)
    __frontier_7997_in_dense_8046 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_in_dense_8021, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, nonempty, visited, ) = kernel_0cdeef05241645d7a9f6ab4efb5e04fe(__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_in_dense_8021, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, nonempty, visited, __frontier_7997_in_dense_8046)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_7997_in_dense_8046 = glam_release!(__frontier_7997_in_dense_8046, glam_args)
        if _frontier_in_dense_8021[]
            _frontier_in_dense_8021 = glam_release!(_frontier_in_dense_8021, glam_args)
            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_9e9c0529ff584730ba7288ded595b383(level, _frontier_alt_8018, level_idx, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _visited_alt_8027, _visited_in_dense_8030, G, frontier, visited, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1))
            if _visited_in_dense_8030[]
                _visited_in_dense_8030 = glam_release!(_visited_in_dense_8030, glam_args)
                _visited_use_dense_8031 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_use_dense_8031, G, frontier, level, level_idx, visited, ) = kernel_56dd316311924ae085db48ecd987e371(_visited_alt_8027, _frontier_alt_8018, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, G, frontier, level, level_idx, visited, _visited_use_dense_8031, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1))
            else
                _visited_in_dense_8030 = glam_release!(_visited_in_dense_8030, glam_args)
                _visited_stored_8032 = glam_dimension_size(visited, 0)
                _visited_stored_8033 = glam_dimension_size(visited, 1)
                _visited_est_8034 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _visited_use_dense_8031 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_use_dense_8031, G, frontier, level, level_idx, visited, ) = kernel_ac58a02b8e124553856fff87f7bb187b(_visited_stored_8032, _visited_stored_8033, _frontier_alt_8018, _visited_alt_8027, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, G, frontier, level, level_idx, visited, _visited_est_8034, _visited_use_dense_8031)
                _visited_est_8034 = glam_release!(_visited_est_8034, glam_args)
                _visited_stored_8032 = glam_release!(_visited_stored_8032, glam_args)
                _visited_stored_8033 = glam_release!(_visited_stored_8033, glam_args)
                if _visited_use_dense_8031[]
                    _visited_alt_8027 = glam_release!(_visited_alt_8027, glam_args)
                    _visited_alt_8027 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(visited, 0), finch_size(visited, 1), ))
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_use_dense_8031, G, frontier, level, level_idx, visited, ) = kernel_ebed27d624c74d06934325bb9dd62f6f(visited, _frontier_alt_8018, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _visited_use_dense_8031, G, frontier, level, level_idx, _visited_alt_8027, finch_size(visited, 0), finch_size(visited, 1))
                else
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, G, frontier, level, level_idx, visited, ) = kernel_4f6eef065a9b4832ad65877d8d6982a4(visited, _frontier_alt_8018, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _visited_alt_8027, G, frontier, level, level_idx, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1))
                    _visited_use_dense_8031 = glam_release!(_visited_use_dense_8031, glam_args)
                    _visited_stored_8035 = glam_dimension_size(visited, 1)
                    _visited_use_dense_8031 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_use_dense_8031, G, frontier, level, level_idx, visited, ) = kernel_6c1f2838b47a446da9a8bc832e12d452(_visited_stored_8035, visited, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, G, frontier, level, level_idx, _visited_use_dense_8031)
                    _visited_stored_8035 = glam_release!(_visited_stored_8035, glam_args)
                    if _visited_use_dense_8031[]
                        _visited_alt_8027 = glam_release!(_visited_alt_8027, glam_args)
                        _visited_alt_8027 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_use_dense_8031, G, frontier, level, level_idx, visited, ) = kernel_ce2b81331747405bab56044dab814646(visited, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_use_dense_8031, G, frontier, level, level_idx, _visited_alt_8027, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
            end
            _visited_in_dense_8030 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, _visited_use_dense_8031, G, frontier, level, level_idx, visited, ) = kernel_9c6d64e71b794f12a585357292b9aea5(_visited_use_dense_8031, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, G, frontier, level, level_idx, visited, _visited_in_dense_8030)
            if _visited_use_dense_8031[]
                _visited_use_dense_8031 = glam_release!(_visited_use_dense_8031, glam_args)
                _frontier_stored_8011 = glam_dimension_size(_frontier_alt_8018, 0)
                _frontier_stored_8012 = glam_dimension_size(_frontier_alt_8018, 1)
                _push_pull_cost_8015 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_8016 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_8017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _push_pull_condition_8017, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_dbabf960fa9341cca68ead6ffe29fea6(_visited_alt_8027, _frontier_stored_8011, _G_T_8010, _frontier_stored_8012, __G_T_8010_stored_8013, G, _G_stored_8014, __frontier_7997_alt_8043, _frontier_7997, _frontier_alt_8018, _visited_in_dense_8030, frontier, level, level_idx, visited, _push_pull_cost_8015, _push_pull_cost_8016, _push_pull_condition_8017)
                _frontier_stored_8011 = glam_release!(_frontier_stored_8011, glam_args)
                _frontier_stored_8012 = glam_release!(_frontier_stored_8012, glam_args)
                _push_pull_cost_8015 = glam_release!(_push_pull_cost_8015, glam_args)
                _push_pull_cost_8016 = glam_release!(_push_pull_cost_8016, glam_args)
                if _push_pull_condition_8017[]
                    _push_pull_condition_8017 = glam_release!(_push_pull_condition_8017, glam_args)
                    __G_T_8010_stored_8048 = glam_dimension_size(_G_T_8010, 1)
                    __frontier_7997_est_8049 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_7997_use_dense_8047 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8047, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_a621edb1b24948f280a731e71e8c8b68(_visited_alt_8027, _frontier_alt_8018, _G_T_8010, __G_T_8010_stored_8048, __frontier_7997_alt_8043, __G_T_8010_stored_8013, _G_stored_8014, _frontier_7997, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_est_8049, __frontier_7997_use_dense_8047)
                    __G_T_8010_stored_8048 = glam_release!(__G_T_8010_stored_8048, glam_args)
                    __frontier_7997_est_8049 = glam_release!(__frontier_7997_est_8049, glam_args)
                    if __frontier_7997_use_dense_8047[]
                        __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                        __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_8018, 0), finch_size(_G_T_8010, 0), ))
                        _short_circuit_8845 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8047, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_ffc3b0f815854c2eb412585793eae6b8(_frontier_alt_8018, _G_T_8010, _visited_alt_8027, __G_T_8010_stored_8013, __frontier_7997_use_dense_8047, _G_stored_8014, _frontier_7997, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_alt_8043, _short_circuit_8845, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1), finch_size(_G_T_8010, 0))
                        _short_circuit_8845 = glam_release!(_short_circuit_8845, glam_args)
                    else
                        _frontier_7997 = glam_release!(_frontier_7997, glam_args)
                        _frontier_7997 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8018, 0), finch_size(_G_T_8010, 0), ))
                        _short_circuit_8897 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_d3b0743db9d949999dc57e2bfe30212c(_frontier_alt_8018, _G_T_8010, _visited_alt_8027, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_stored_8014, _visited_in_dense_8030, G, frontier, level, level_idx, visited, _frontier_7997, _short_circuit_8897, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1), finch_size(_G_T_8010, 0))
                        __frontier_7997_use_dense_8047 = glam_release!(__frontier_7997_use_dense_8047, glam_args)
                        _short_circuit_8897 = glam_release!(_short_circuit_8897, glam_args)
                        __frontier_7997_stored_8050 = glam_dimension_size(_frontier_7997, 1)
                        __frontier_7997_use_dense_8047 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8047, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_9f49d235c62c4aa49948520e04faa19d(__frontier_7997_stored_8050, _frontier_7997, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_use_dense_8047)
                        __frontier_7997_stored_8050 = glam_release!(__frontier_7997_stored_8050, glam_args)
                        if __frontier_7997_use_dense_8047[]
                            __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                            __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1), ))
                            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8047, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_a6808f68b28d4559a9ced17555c5b974(_frontier_7997, __G_T_8010_stored_8013, __frontier_7997_use_dense_8047, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_alt_8043, finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1))
                        end
                    end
                    __frontier_7997_in_dense_8046 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_c268268a72344d2e987cc9bc637ae81c(__frontier_7997_use_dense_8047, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_in_dense_8046)
                    __frontier_7997_use_dense_8047 = glam_release!(__frontier_7997_use_dense_8047, glam_args)
                else
                    _push_pull_condition_8017 = glam_release!(_push_pull_condition_8017, glam_args)
                    _G_stored_8052 = glam_dimension_size(G, 1)
                    __frontier_7997_est_8053 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_7997_use_dense_8051 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8051, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_f3e493c0d74f48b6a162db9c4b7f5b74(_visited_alt_8027, _frontier_alt_8018, G, _G_stored_8052, __frontier_7997_alt_8043, __G_T_8010_stored_8013, _G_T_8010, _G_stored_8014, _frontier_7997, _visited_in_dense_8030, frontier, level, level_idx, visited, __frontier_7997_est_8053, __frontier_7997_use_dense_8051)
                    __frontier_7997_est_8053 = glam_release!(__frontier_7997_est_8053, glam_args)
                    _G_stored_8052 = glam_release!(_G_stored_8052, glam_args)
                    if __frontier_7997_use_dense_8051[]
                        __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                        __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_8018, 0), finch_size(G, 1), ))
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8051, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_88d2ad61f46d4d20be507a6395c9af45(_frontier_alt_8018, G, _visited_alt_8027, __G_T_8010_stored_8013, __frontier_7997_use_dense_8051, _G_T_8010, _G_stored_8014, _frontier_7997, _visited_in_dense_8030, frontier, level, level_idx, visited, __frontier_7997_alt_8043, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1), finch_size(G, 1))
                    else
                        _frontier_7997 = glam_release!(_frontier_7997, glam_args)
                        _frontier_7997 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8018, 0), finch_size(G, 1), ))
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_8d1dabe308764447bc55679ac97613e7(_frontier_alt_8018, G, _visited_alt_8027, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _visited_in_dense_8030, frontier, level, level_idx, visited, _frontier_7997, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1), finch_size(G, 1))
                        __frontier_7997_use_dense_8051 = glam_release!(__frontier_7997_use_dense_8051, glam_args)
                        __frontier_7997_stored_8054 = glam_dimension_size(_frontier_7997, 1)
                        __frontier_7997_use_dense_8051 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8051, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_9f49d235c62c4aa49948520e04faa19d(__frontier_7997_stored_8054, _frontier_7997, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_use_dense_8051)
                        __frontier_7997_stored_8054 = glam_release!(__frontier_7997_stored_8054, glam_args)
                        if __frontier_7997_use_dense_8051[]
                            __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                            __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1), ))
                            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8051, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_a6808f68b28d4559a9ced17555c5b974(_frontier_7997, __G_T_8010_stored_8013, __frontier_7997_use_dense_8051, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_alt_8043, finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1))
                        end
                    end
                    __frontier_7997_in_dense_8046 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_c268268a72344d2e987cc9bc637ae81c(__frontier_7997_use_dense_8051, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_in_dense_8046)
                    __frontier_7997_use_dense_8051 = glam_release!(__frontier_7997_use_dense_8051, glam_args)
                end
            else
                _visited_use_dense_8031 = glam_release!(_visited_use_dense_8031, glam_args)
                _visited_stored_8087 = glam_dimension_size(visited, 1)
                _frontier_stored_8011 = glam_dimension_size(_frontier_alt_8018, 0)
                _frontier_stored_8012 = glam_dimension_size(_frontier_alt_8018, 1)
                _push_pull_cost_8015 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_8016 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_8017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _push_pull_condition_8017, _visited_alt_8027, _visited_in_dense_8030, _visited_stored_8087, G, frontier, level, level_idx, visited, ) = kernel_56d7aa257cae47b29d00ba47138a33ee(visited, _frontier_stored_8011, _visited_stored_8087, _G_T_8010, _frontier_stored_8012, __G_T_8010_stored_8013, G, _G_stored_8014, __frontier_7997_alt_8043, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, frontier, level, level_idx, _push_pull_cost_8015, _push_pull_cost_8016, _push_pull_condition_8017)
                _frontier_stored_8011 = glam_release!(_frontier_stored_8011, glam_args)
                _frontier_stored_8012 = glam_release!(_frontier_stored_8012, glam_args)
                _push_pull_cost_8015 = glam_release!(_push_pull_cost_8015, glam_args)
                _push_pull_cost_8016 = glam_release!(_push_pull_cost_8016, glam_args)
                if _push_pull_condition_8017[]
                    _push_pull_condition_8017 = glam_release!(_push_pull_condition_8017, glam_args)
                    __G_T_8010_stored_8056 = glam_dimension_size(_G_T_8010, 1)
                    __frontier_7997_est_8057 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_7997_use_dense_8055 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8055, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_b7dd4f28f06b40e08ce7ed013a8b6295(visited, _frontier_alt_8018, _visited_stored_8087, _G_T_8010, __G_T_8010_stored_8056, __frontier_7997_alt_8043, __G_T_8010_stored_8013, _G_stored_8014, _frontier_7997, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, __frontier_7997_est_8057, __frontier_7997_use_dense_8055)
                    __G_T_8010_stored_8056 = glam_release!(__G_T_8010_stored_8056, glam_args)
                    __frontier_7997_est_8057 = glam_release!(__frontier_7997_est_8057, glam_args)
                    _visited_stored_8087 = glam_release!(_visited_stored_8087, glam_args)
                    if __frontier_7997_use_dense_8055[]
                        __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                        __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_8018, 0), finch_size(_G_T_8010, 0), ))
                        _short_circuit_9489 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8055, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_88554973628d43e5b09977663b2d9751(_frontier_alt_8018, _G_T_8010, visited, __G_T_8010_stored_8013, __frontier_7997_use_dense_8055, _G_stored_8014, _frontier_7997, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, __frontier_7997_alt_8043, _short_circuit_9489, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1), finch_size(_G_T_8010, 0))
                        _short_circuit_9489 = glam_release!(_short_circuit_9489, glam_args)
                    else
                        _frontier_7997 = glam_release!(_frontier_7997, glam_args)
                        _frontier_7997 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8018, 0), finch_size(_G_T_8010, 0), ))
                        _short_circuit_9541 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_090e6b0e70c24d4e816151cf0bef07ca(_frontier_alt_8018, _G_T_8010, visited, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_stored_8014, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, _frontier_7997, _short_circuit_9541, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1), finch_size(_G_T_8010, 0))
                        __frontier_7997_use_dense_8055 = glam_release!(__frontier_7997_use_dense_8055, glam_args)
                        _short_circuit_9541 = glam_release!(_short_circuit_9541, glam_args)
                        __frontier_7997_stored_8058 = glam_dimension_size(_frontier_7997, 1)
                        __frontier_7997_use_dense_8055 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8055, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_9f49d235c62c4aa49948520e04faa19d(__frontier_7997_stored_8058, _frontier_7997, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_use_dense_8055)
                        __frontier_7997_stored_8058 = glam_release!(__frontier_7997_stored_8058, glam_args)
                        if __frontier_7997_use_dense_8055[]
                            __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                            __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1), ))
                            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8055, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_a6808f68b28d4559a9ced17555c5b974(_frontier_7997, __G_T_8010_stored_8013, __frontier_7997_use_dense_8055, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_alt_8043, finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1))
                        end
                    end
                    __frontier_7997_in_dense_8046 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_c268268a72344d2e987cc9bc637ae81c(__frontier_7997_use_dense_8055, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_in_dense_8046)
                    __frontier_7997_use_dense_8055 = glam_release!(__frontier_7997_use_dense_8055, glam_args)
                else
                    _push_pull_condition_8017 = glam_release!(_push_pull_condition_8017, glam_args)
                    _G_stored_8060 = glam_dimension_size(G, 1)
                    __frontier_7997_est_8061 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_7997_use_dense_8059 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8059, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_9fae439690dd46e7bfd09cb45170fe93(visited, _frontier_alt_8018, G, _visited_stored_8087, _G_stored_8060, __frontier_7997_alt_8043, __G_T_8010_stored_8013, _G_T_8010, _G_stored_8014, _frontier_7997, _visited_alt_8027, _visited_in_dense_8030, frontier, level, level_idx, __frontier_7997_est_8061, __frontier_7997_use_dense_8059)
                    __frontier_7997_est_8061 = glam_release!(__frontier_7997_est_8061, glam_args)
                    _G_stored_8060 = glam_release!(_G_stored_8060, glam_args)
                    _visited_stored_8087 = glam_release!(_visited_stored_8087, glam_args)
                    if __frontier_7997_use_dense_8059[]
                        __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                        __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_8018, 0), finch_size(G, 1), ))
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8059, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_187185218a5b4ce38ad156d58956a255(_frontier_alt_8018, G, visited, __G_T_8010_stored_8013, __frontier_7997_use_dense_8059, _G_T_8010, _G_stored_8014, _frontier_7997, _visited_alt_8027, _visited_in_dense_8030, frontier, level, level_idx, __frontier_7997_alt_8043, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1), finch_size(G, 1))
                    else
                        _frontier_7997 = glam_release!(_frontier_7997, glam_args)
                        _frontier_7997 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8018, 0), finch_size(G, 1), ))
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_961bab95b6954390a8a548ae1cf5346b(_frontier_alt_8018, G, visited, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _visited_alt_8027, _visited_in_dense_8030, frontier, level, level_idx, _frontier_7997, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1), finch_size(G, 1))
                        __frontier_7997_use_dense_8059 = glam_release!(__frontier_7997_use_dense_8059, glam_args)
                        __frontier_7997_stored_8062 = glam_dimension_size(_frontier_7997, 1)
                        __frontier_7997_use_dense_8059 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8059, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_9f49d235c62c4aa49948520e04faa19d(__frontier_7997_stored_8062, _frontier_7997, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_use_dense_8059)
                        __frontier_7997_stored_8062 = glam_release!(__frontier_7997_stored_8062, glam_args)
                        if __frontier_7997_use_dense_8059[]
                            __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                            __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1), ))
                            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8059, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_a6808f68b28d4559a9ced17555c5b974(_frontier_7997, __G_T_8010_stored_8013, __frontier_7997_use_dense_8059, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_alt_8043, finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1))
                        end
                    end
                    __frontier_7997_in_dense_8046 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_c268268a72344d2e987cc9bc637ae81c(__frontier_7997_use_dense_8059, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_in_dense_8046)
                    __frontier_7997_use_dense_8059 = glam_release!(__frontier_7997_use_dense_8059, glam_args)
                end
            end
        else
            _frontier_in_dense_8021 = glam_release!(_frontier_in_dense_8021, glam_args)
            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_faad66a049dc4289bc72042c0c62438f(level, frontier, level_idx, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, visited, finch_size(frontier, 0), finch_size(frontier, 1))
            if _visited_in_dense_8030[]
                _visited_in_dense_8030 = glam_release!(_visited_in_dense_8030, glam_args)
                _visited_use_dense_8036 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_use_dense_8036, G, frontier, level, level_idx, visited, ) = kernel_d9fb60b4f0f44fe4b648e1eaf7c94662(_visited_alt_8027, frontier, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, G, level, level_idx, visited, _visited_use_dense_8036, finch_size(frontier, 0), finch_size(frontier, 1))
            else
                _visited_in_dense_8030 = glam_release!(_visited_in_dense_8030, glam_args)
                _frontier_stored_8037 = glam_dimension_size(frontier, 0)
                _frontier_stored_8038 = glam_dimension_size(frontier, 1)
                _visited_stored_8039 = glam_dimension_size(visited, 0)
                _visited_stored_8040 = glam_dimension_size(visited, 1)
                _visited_est_8041 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _visited_use_dense_8036 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_use_dense_8036, G, frontier, level, level_idx, visited, ) = kernel_aa9c1f5411fc41b3a26382a20b69be8b(_visited_stored_8039, _visited_stored_8040, _frontier_stored_8037, _frontier_stored_8038, _visited_alt_8027, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, G, frontier, level, level_idx, visited, _visited_est_8041, _visited_use_dense_8036)
                _frontier_stored_8037 = glam_release!(_frontier_stored_8037, glam_args)
                _frontier_stored_8038 = glam_release!(_frontier_stored_8038, glam_args)
                _visited_est_8041 = glam_release!(_visited_est_8041, glam_args)
                _visited_stored_8039 = glam_release!(_visited_stored_8039, glam_args)
                _visited_stored_8040 = glam_release!(_visited_stored_8040, glam_args)
                if _visited_use_dense_8036[]
                    _visited_alt_8027 = glam_release!(_visited_alt_8027, glam_args)
                    _visited_alt_8027 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(visited, 0), finch_size(visited, 1), ))
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_use_dense_8036, G, frontier, level, level_idx, visited, ) = kernel_99de85c44f844c8f8076a7e6a5c5c9ec(visited, frontier, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_use_dense_8036, G, level, level_idx, _visited_alt_8027, finch_size(visited, 0), finch_size(visited, 1))
                else
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, G, frontier, level, level_idx, visited, ) = kernel_dd0b5fc125c34984b0193f713817b020(visited, frontier, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, G, level, level_idx, finch_size(frontier, 0), finch_size(frontier, 1))
                    _visited_use_dense_8036 = glam_release!(_visited_use_dense_8036, glam_args)
                    _visited_stored_8042 = glam_dimension_size(visited, 1)
                    _visited_use_dense_8036 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_use_dense_8036, G, frontier, level, level_idx, visited, ) = kernel_6c1f2838b47a446da9a8bc832e12d452(_visited_stored_8042, visited, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, G, frontier, level, level_idx, _visited_use_dense_8036)
                    _visited_stored_8042 = glam_release!(_visited_stored_8042, glam_args)
                    if _visited_use_dense_8036[]
                        _visited_alt_8027 = glam_release!(_visited_alt_8027, glam_args)
                        _visited_alt_8027 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_use_dense_8036, G, frontier, level, level_idx, visited, ) = kernel_ce2b81331747405bab56044dab814646(visited, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_use_dense_8036, G, frontier, level, level_idx, _visited_alt_8027, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
            end
            _visited_in_dense_8030 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, _visited_use_dense_8036, G, frontier, level, level_idx, visited, ) = kernel_9c6d64e71b794f12a585357292b9aea5(_visited_use_dense_8036, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, G, frontier, level, level_idx, visited, _visited_in_dense_8030)
            if _visited_use_dense_8036[]
                _visited_use_dense_8036 = glam_release!(_visited_use_dense_8036, glam_args)
                _frontier_stored_8011 = glam_dimension_size(frontier, 0)
                _frontier_stored_8012 = glam_dimension_size(frontier, 1)
                _push_pull_cost_8015 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_8016 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_8017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _push_pull_condition_8017, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_dbabf960fa9341cca68ead6ffe29fea6(_visited_alt_8027, _frontier_stored_8011, _G_T_8010, _frontier_stored_8012, __G_T_8010_stored_8013, G, _G_stored_8014, __frontier_7997_alt_8043, _frontier_7997, _frontier_alt_8018, _visited_in_dense_8030, frontier, level, level_idx, visited, _push_pull_cost_8015, _push_pull_cost_8016, _push_pull_condition_8017)
                _frontier_stored_8011 = glam_release!(_frontier_stored_8011, glam_args)
                _frontier_stored_8012 = glam_release!(_frontier_stored_8012, glam_args)
                _push_pull_cost_8015 = glam_release!(_push_pull_cost_8015, glam_args)
                _push_pull_cost_8016 = glam_release!(_push_pull_cost_8016, glam_args)
                if _push_pull_condition_8017[]
                    _push_pull_condition_8017 = glam_release!(_push_pull_condition_8017, glam_args)
                    _frontier_stored_8064 = glam_dimension_size(frontier, 0)
                    _frontier_stored_8065 = glam_dimension_size(frontier, 1)
                    __G_T_8010_stored_8066 = glam_dimension_size(_G_T_8010, 1)
                    __frontier_7997_est_8067 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_7997_use_dense_8063 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8063, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_6b66da2fb5514f5aac1e2ef1a73c1a52(_visited_alt_8027, _frontier_stored_8064, _G_T_8010, _frontier_stored_8065, __G_T_8010_stored_8066, __frontier_7997_alt_8043, __G_T_8010_stored_8013, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_est_8067, __frontier_7997_use_dense_8063)
                    __G_T_8010_stored_8066 = glam_release!(__G_T_8010_stored_8066, glam_args)
                    __frontier_7997_est_8067 = glam_release!(__frontier_7997_est_8067, glam_args)
                    _frontier_stored_8064 = glam_release!(_frontier_stored_8064, glam_args)
                    _frontier_stored_8065 = glam_release!(_frontier_stored_8065, glam_args)
                    if __frontier_7997_use_dense_8063[]
                        __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                        __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(_G_T_8010, 0), ))
                        _short_circuit_10463 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8063, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_123aa402889541cd90cef697c5f1e6e5(frontier, _G_T_8010, _visited_alt_8027, __G_T_8010_stored_8013, __frontier_7997_use_dense_8063, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_in_dense_8030, G, level, level_idx, visited, __frontier_7997_alt_8043, _short_circuit_10463, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8010, 0))
                        _short_circuit_10463 = glam_release!(_short_circuit_10463, glam_args)
                    else
                        _frontier_7997 = glam_release!(_frontier_7997, glam_args)
                        _frontier_7997 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_8010, 0), ))
                        _short_circuit_10515 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_11d897f3c2494549aea5bedf0f47a2f8(frontier, _G_T_8010, _visited_alt_8027, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_stored_8014, _frontier_alt_8018, _visited_in_dense_8030, G, level, level_idx, visited, _frontier_7997, _short_circuit_10515, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8010, 0))
                        __frontier_7997_use_dense_8063 = glam_release!(__frontier_7997_use_dense_8063, glam_args)
                        _short_circuit_10515 = glam_release!(_short_circuit_10515, glam_args)
                        __frontier_7997_stored_8068 = glam_dimension_size(_frontier_7997, 1)
                        __frontier_7997_use_dense_8063 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8063, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_9f49d235c62c4aa49948520e04faa19d(__frontier_7997_stored_8068, _frontier_7997, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_use_dense_8063)
                        __frontier_7997_stored_8068 = glam_release!(__frontier_7997_stored_8068, glam_args)
                        if __frontier_7997_use_dense_8063[]
                            __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                            __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1), ))
                            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8063, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_a6808f68b28d4559a9ced17555c5b974(_frontier_7997, __G_T_8010_stored_8013, __frontier_7997_use_dense_8063, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_alt_8043, finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1))
                        end
                    end
                    __frontier_7997_in_dense_8046 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_c268268a72344d2e987cc9bc637ae81c(__frontier_7997_use_dense_8063, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_in_dense_8046)
                    __frontier_7997_use_dense_8063 = glam_release!(__frontier_7997_use_dense_8063, glam_args)
                else
                    _push_pull_condition_8017 = glam_release!(_push_pull_condition_8017, glam_args)
                    _frontier_stored_8070 = glam_dimension_size(frontier, 0)
                    _frontier_stored_8071 = glam_dimension_size(frontier, 1)
                    _G_stored_8072 = glam_dimension_size(G, 1)
                    __frontier_7997_est_8073 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_7997_use_dense_8069 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8069, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_7f81ed318ca54083a416740a59cbb5c1(_visited_alt_8027, _frontier_stored_8070, _frontier_stored_8071, G, _G_stored_8072, __frontier_7997_alt_8043, __G_T_8010_stored_8013, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_in_dense_8030, frontier, level, level_idx, visited, __frontier_7997_est_8073, __frontier_7997_use_dense_8069)
                    __frontier_7997_est_8073 = glam_release!(__frontier_7997_est_8073, glam_args)
                    _G_stored_8072 = glam_release!(_G_stored_8072, glam_args)
                    _frontier_stored_8070 = glam_release!(_frontier_stored_8070, glam_args)
                    _frontier_stored_8071 = glam_release!(_frontier_stored_8071, glam_args)
                    if __frontier_7997_use_dense_8069[]
                        __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                        __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8069, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_b51f093daf314ec9861ea4e19c8560c7(frontier, G, _visited_alt_8027, __G_T_8010_stored_8013, __frontier_7997_use_dense_8069, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_in_dense_8030, level, level_idx, visited, __frontier_7997_alt_8043, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    else
                        _frontier_7997 = glam_release!(_frontier_7997, glam_args)
                        _frontier_7997 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_4a522ecaf5cd4d32b5c7bcd8707ff59a(frontier, G, _visited_alt_8027, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_in_dense_8030, level, level_idx, visited, _frontier_7997, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_7997_use_dense_8069 = glam_release!(__frontier_7997_use_dense_8069, glam_args)
                        __frontier_7997_stored_8074 = glam_dimension_size(_frontier_7997, 1)
                        __frontier_7997_use_dense_8069 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8069, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_9f49d235c62c4aa49948520e04faa19d(__frontier_7997_stored_8074, _frontier_7997, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_use_dense_8069)
                        __frontier_7997_stored_8074 = glam_release!(__frontier_7997_stored_8074, glam_args)
                        if __frontier_7997_use_dense_8069[]
                            __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                            __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1), ))
                            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8069, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_a6808f68b28d4559a9ced17555c5b974(_frontier_7997, __G_T_8010_stored_8013, __frontier_7997_use_dense_8069, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_alt_8043, finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1))
                        end
                    end
                    __frontier_7997_in_dense_8046 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_c268268a72344d2e987cc9bc637ae81c(__frontier_7997_use_dense_8069, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_in_dense_8046)
                    __frontier_7997_use_dense_8069 = glam_release!(__frontier_7997_use_dense_8069, glam_args)
                end
            else
                _visited_use_dense_8036 = glam_release!(_visited_use_dense_8036, glam_args)
                _visited_stored_8088 = glam_dimension_size(visited, 1)
                _frontier_stored_8011 = glam_dimension_size(frontier, 0)
                _frontier_stored_8012 = glam_dimension_size(frontier, 1)
                _push_pull_cost_8015 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_8016 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_8017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _push_pull_condition_8017, _visited_alt_8027, _visited_in_dense_8030, _visited_stored_8088, G, frontier, level, level_idx, visited, ) = kernel_56d7aa257cae47b29d00ba47138a33ee(visited, _frontier_stored_8011, _visited_stored_8088, _G_T_8010, _frontier_stored_8012, __G_T_8010_stored_8013, G, _G_stored_8014, __frontier_7997_alt_8043, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, frontier, level, level_idx, _push_pull_cost_8015, _push_pull_cost_8016, _push_pull_condition_8017)
                _frontier_stored_8011 = glam_release!(_frontier_stored_8011, glam_args)
                _frontier_stored_8012 = glam_release!(_frontier_stored_8012, glam_args)
                _push_pull_cost_8015 = glam_release!(_push_pull_cost_8015, glam_args)
                _push_pull_cost_8016 = glam_release!(_push_pull_cost_8016, glam_args)
                if _push_pull_condition_8017[]
                    _push_pull_condition_8017 = glam_release!(_push_pull_condition_8017, glam_args)
                    _frontier_stored_8076 = glam_dimension_size(frontier, 0)
                    _frontier_stored_8077 = glam_dimension_size(frontier, 1)
                    __G_T_8010_stored_8078 = glam_dimension_size(_G_T_8010, 1)
                    __frontier_7997_est_8079 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_7997_use_dense_8075 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8075, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_611dd55c53fa415cbd89f2438290116e(visited, _frontier_stored_8076, _visited_stored_8088, _G_T_8010, _frontier_stored_8077, __G_T_8010_stored_8078, __frontier_7997_alt_8043, __G_T_8010_stored_8013, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, __frontier_7997_est_8079, __frontier_7997_use_dense_8075)
                    __G_T_8010_stored_8078 = glam_release!(__G_T_8010_stored_8078, glam_args)
                    __frontier_7997_est_8079 = glam_release!(__frontier_7997_est_8079, glam_args)
                    _frontier_stored_8076 = glam_release!(_frontier_stored_8076, glam_args)
                    _frontier_stored_8077 = glam_release!(_frontier_stored_8077, glam_args)
                    _visited_stored_8088 = glam_release!(_visited_stored_8088, glam_args)
                    if __frontier_7997_use_dense_8075[]
                        __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                        __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(_G_T_8010, 0), ))
                        _short_circuit_11115 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8075, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_5ab5bf08a6314819bec12d349b6e92d9(frontier, _G_T_8010, visited, __G_T_8010_stored_8013, __frontier_7997_use_dense_8075, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, level, level_idx, __frontier_7997_alt_8043, _short_circuit_11115, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8010, 0))
                        _short_circuit_11115 = glam_release!(_short_circuit_11115, glam_args)
                    else
                        _frontier_7997 = glam_release!(_frontier_7997, glam_args)
                        _frontier_7997 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_8010, 0), ))
                        _short_circuit_11167 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_93d4f4d52d174174909b7bb175b3d6e3(frontier, _G_T_8010, visited, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, level, level_idx, _frontier_7997, _short_circuit_11167, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8010, 0))
                        __frontier_7997_use_dense_8075 = glam_release!(__frontier_7997_use_dense_8075, glam_args)
                        _short_circuit_11167 = glam_release!(_short_circuit_11167, glam_args)
                        __frontier_7997_stored_8080 = glam_dimension_size(_frontier_7997, 1)
                        __frontier_7997_use_dense_8075 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8075, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_9f49d235c62c4aa49948520e04faa19d(__frontier_7997_stored_8080, _frontier_7997, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_use_dense_8075)
                        __frontier_7997_stored_8080 = glam_release!(__frontier_7997_stored_8080, glam_args)
                        if __frontier_7997_use_dense_8075[]
                            __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                            __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1), ))
                            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8075, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_a6808f68b28d4559a9ced17555c5b974(_frontier_7997, __G_T_8010_stored_8013, __frontier_7997_use_dense_8075, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_alt_8043, finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1))
                        end
                    end
                    __frontier_7997_in_dense_8046 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_c268268a72344d2e987cc9bc637ae81c(__frontier_7997_use_dense_8075, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_in_dense_8046)
                    __frontier_7997_use_dense_8075 = glam_release!(__frontier_7997_use_dense_8075, glam_args)
                else
                    _push_pull_condition_8017 = glam_release!(_push_pull_condition_8017, glam_args)
                    _frontier_stored_8082 = glam_dimension_size(frontier, 0)
                    _frontier_stored_8083 = glam_dimension_size(frontier, 1)
                    _G_stored_8084 = glam_dimension_size(G, 1)
                    __frontier_7997_est_8085 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_7997_use_dense_8081 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8081, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_ededba38c4164d17bc3ffa19585fdcd6(visited, _frontier_stored_8082, _frontier_stored_8083, G, _visited_stored_8088, _G_stored_8084, __frontier_7997_alt_8043, __G_T_8010_stored_8013, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, frontier, level, level_idx, __frontier_7997_est_8085, __frontier_7997_use_dense_8081)
                    __frontier_7997_est_8085 = glam_release!(__frontier_7997_est_8085, glam_args)
                    _G_stored_8084 = glam_release!(_G_stored_8084, glam_args)
                    _frontier_stored_8082 = glam_release!(_frontier_stored_8082, glam_args)
                    _frontier_stored_8083 = glam_release!(_frontier_stored_8083, glam_args)
                    _visited_stored_8088 = glam_release!(_visited_stored_8088, glam_args)
                    if __frontier_7997_use_dense_8081[]
                        __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                        __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8081, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_05841f70af5247508a8e4140fa290665(frontier, G, visited, __G_T_8010_stored_8013, __frontier_7997_use_dense_8081, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, level, level_idx, __frontier_7997_alt_8043, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    else
                        _frontier_7997 = glam_release!(_frontier_7997, glam_args)
                        _frontier_7997 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_ada76c5a6caa44d5b53dcd1a817ae49f(frontier, G, visited, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, level, level_idx, _frontier_7997, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_7997_use_dense_8081 = glam_release!(__frontier_7997_use_dense_8081, glam_args)
                        __frontier_7997_stored_8086 = glam_dimension_size(_frontier_7997, 1)
                        __frontier_7997_use_dense_8081 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8081, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_9f49d235c62c4aa49948520e04faa19d(__frontier_7997_stored_8086, _frontier_7997, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_use_dense_8081)
                        __frontier_7997_stored_8086 = glam_release!(__frontier_7997_stored_8086, glam_args)
                        if __frontier_7997_use_dense_8081[]
                            __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
                            __frontier_7997_alt_8043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1), ))
                            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_use_dense_8081, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_a6808f68b28d4559a9ced17555c5b974(_frontier_7997, __G_T_8010_stored_8013, __frontier_7997_use_dense_8081, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_alt_8043, finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1))
                        end
                    end
                    __frontier_7997_in_dense_8046 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_c268268a72344d2e987cc9bc637ae81c(__frontier_7997_use_dense_8081, __G_T_8010_stored_8013, __frontier_7997_alt_8043, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, __frontier_7997_in_dense_8046)
                    __frontier_7997_use_dense_8081 = glam_release!(__frontier_7997_use_dense_8081, glam_args)
                end
            end
        end
        if __frontier_7997_in_dense_8046[]
            __frontier_7997_stored_8023 = glam_dimension_size(__frontier_7997_alt_8043, 0)
            __frontier_7997_stored_8024 = glam_dimension_size(__frontier_7997_alt_8043, 1)
            _frontier_est_8025 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_8022 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_961a7e9020ea4d2192d701fb7a397939(__frontier_7997_stored_8023, __frontier_7997_stored_8024, _frontier_alt_8018, __G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, _frontier_est_8025, _frontier_use_dense_8022)
            __frontier_7997_stored_8023 = glam_release!(__frontier_7997_stored_8023, glam_args)
            __frontier_7997_stored_8024 = glam_release!(__frontier_7997_stored_8024, glam_args)
            _frontier_est_8025 = glam_release!(_frontier_est_8025, glam_args)
            if _frontier_use_dense_8022[]
                _frontier_alt_8018 = glam_release!(_frontier_alt_8018, glam_args)
                _frontier_alt_8018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_7997_alt_8043, 0), finch_size(__frontier_7997_alt_8043, 1), ))
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_626c286ba53740b182b1bb20adf5df6d(__frontier_7997_alt_8043, __G_T_8010_stored_8013, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, _frontier_alt_8018, finch_size(__frontier_7997_alt_8043, 0), finch_size(__frontier_7997_alt_8043, 1))
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_7997_alt_8043, 0), finch_size(__frontier_7997_alt_8043, 1), ))
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_05c1ddceaa2f4a6ba6b2096dba51ad0c(__frontier_7997_alt_8043, __G_T_8010_stored_8013, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, level, level_idx, visited, frontier, finch_size(__frontier_7997_alt_8043, 0), finch_size(__frontier_7997_alt_8043, 1))
                _frontier_use_dense_8022 = glam_release!(_frontier_use_dense_8022, glam_args)
                _frontier_stored_8026 = glam_dimension_size(frontier, 1)
                _frontier_use_dense_8022 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_d7e5d69023084062853cdc1b2268f2e1(_frontier_stored_8026, frontier, __G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, level, level_idx, visited, _frontier_use_dense_8022)
                _frontier_stored_8026 = glam_release!(_frontier_stored_8026, glam_args)
                if _frontier_use_dense_8022[]
                    _frontier_alt_8018 = glam_release!(_frontier_alt_8018, glam_args)
                    _frontier_alt_8018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(frontier, 1), ))
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_74b032e1378e40308303ded1afc261c9(frontier, __G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, level, level_idx, visited, _frontier_alt_8018, finch_size(frontier, 0), finch_size(frontier, 1))
                end
            end
        else
            __frontier_7997_stored_8023 = glam_dimension_size(_frontier_7997, 0)
            __frontier_7997_stored_8024 = glam_dimension_size(_frontier_7997, 1)
            _frontier_est_8025 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_8022 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_961a7e9020ea4d2192d701fb7a397939(__frontier_7997_stored_8023, __frontier_7997_stored_8024, _frontier_alt_8018, __G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, _frontier_est_8025, _frontier_use_dense_8022)
            __frontier_7997_stored_8023 = glam_release!(__frontier_7997_stored_8023, glam_args)
            __frontier_7997_stored_8024 = glam_release!(__frontier_7997_stored_8024, glam_args)
            _frontier_est_8025 = glam_release!(_frontier_est_8025, glam_args)
            if _frontier_use_dense_8022[]
                _frontier_alt_8018 = glam_release!(_frontier_alt_8018, glam_args)
                _frontier_alt_8018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1), ))
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_341fa3df22404635bcfd346fedc8a594(_frontier_7997, __G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, _frontier_alt_8018, finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1))
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1), ))
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_2da7f3cedb0b4efda7b4057580fa0dd6(_frontier_7997, __G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, level, level_idx, visited, frontier, finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1))
                _frontier_use_dense_8022 = glam_release!(_frontier_use_dense_8022, glam_args)
                _frontier_stored_8026 = glam_dimension_size(frontier, 1)
                _frontier_use_dense_8022 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_d7e5d69023084062853cdc1b2268f2e1(_frontier_stored_8026, frontier, __G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, level, level_idx, visited, _frontier_use_dense_8022)
                _frontier_stored_8026 = glam_release!(_frontier_stored_8026, glam_args)
                if _frontier_use_dense_8022[]
                    _frontier_alt_8018 = glam_release!(_frontier_alt_8018, glam_args)
                    _frontier_alt_8018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1), ))
                    (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_341fa3df22404635bcfd346fedc8a594(_frontier_7997, __G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, _frontier_alt_8018, finch_size(_frontier_7997, 0), finch_size(_frontier_7997, 1))
                end
            end
        end
        _frontier_in_dense_8021 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_in_dense_8021, _frontier_use_dense_8022, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, ) = kernel_981336f1d56c4588a1a0a4bb2888b439(_frontier_use_dense_8022, level_idx, __G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, visited, _frontier_in_dense_8021)
        if _frontier_use_dense_8022[]
            _frontier_use_dense_8022 = glam_release!(_frontier_use_dense_8022, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_in_dense_8021, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, nonempty, visited, ) = kernel_fbf1e37db8b2478c8090dc6cc1d6f9eb(_frontier_alt_8018, __G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_in_dense_8021, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_8018, 0), finch_size(_frontier_alt_8018, 1))
        else
            _frontier_use_dense_8022 = glam_release!(_frontier_use_dense_8022, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_in_dense_8021, _visited_alt_8027, _visited_in_dense_8030, G, frontier, level, level_idx, nonempty, visited, ) = kernel_2ce45e0925084b2ea2abdd7ec45005ad(frontier, __G_T_8010_stored_8013, __frontier_7997_alt_8043, __frontier_7997_in_dense_8046, _G_T_8010, _G_stored_8014, _frontier_7997, _frontier_alt_8018, _frontier_in_dense_8021, _visited_alt_8027, _visited_in_dense_8030, G, level, level_idx, visited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    __G_T_8010_stored_8013 = glam_release!(__G_T_8010_stored_8013, glam_args)
    __frontier_7997_alt_8043 = glam_release!(__frontier_7997_alt_8043, glam_args)
    _G_T_8010 = glam_release!(_G_T_8010, glam_args)
    _G_stored_8014 = glam_release!(_G_stored_8014, glam_args)
    _frontier_7997 = glam_release!(_frontier_7997, glam_args)
    _frontier_alt_8018 = glam_release!(_frontier_alt_8018, glam_args)
    _visited_alt_8027 = glam_release!(_visited_alt_8027, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    visited = glam_release!(visited, glam_args)
    if _frontier_in_dense_8021[]
        _frontier_in_dense_8021 = glam_release!(_frontier_in_dense_8021, glam_args)
    else
        _frontier_in_dense_8021 = glam_release!(_frontier_in_dense_8021, glam_args)
    end
    if _visited_in_dense_8030[]
        _visited_in_dense_8030 = glam_release!(_visited_in_dense_8030, glam_args)
    else
        _visited_in_dense_8030 = glam_release!(_visited_in_dense_8030, glam_args)
    end
    if __frontier_7997_in_dense_8046[]
        __frontier_7997_in_dense_8046 = glam_release!(__frontier_7997_in_dense_8046, glam_args)
    else
        __frontier_7997_in_dense_8046 = glam_release!(__frontier_7997_in_dense_8046, glam_args)
    end
    return (level, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = multi_source_bfs(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
