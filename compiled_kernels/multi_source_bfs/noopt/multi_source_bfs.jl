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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#5582 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#5583 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#5582, #init_arg#5583, G, S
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#5584 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#5585 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#5584, #init_arg#5585, G, S, level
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#5586 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#5587 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#5586, #init_arg#5587, G, frontier, level, level_idx, nonempty, visited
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #init_arg#5593 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#5594 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#5579, #init_arg#5593, #init_arg#5594, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f10c60964c7141f9abffbb0ef86ce9a1(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := finch_size(v0,0)
        v8[] := finch_size(v0,1)
        return v1,v7,v8,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 4
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#5595 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#5602 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#5603 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#5579, #frontier_alt#5592, #frontier_in_dense#5595, #init_arg#5602, #init_arg#5603, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_39d3ea74d6d84380b5455fd4997a1687(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := false
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v2,v8,v9,v10,v3,v4,v5,v6,v7,v0
    end
end)

# block kernel 5
# arguments: #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#5595 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#5618 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#5619 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#5579, #frontier_alt#5592, #frontier_in_dense#5595, #init_arg#5618, #init_arg#5619, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_c33017961be24dcb9ae1ea0b0bf88f67(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10[] := false
        v11[] := finch_size(v0,0)
        v12[] := finch_size(v0,1)
        return v0,v1,v2,v11,v12,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 6
# arguments: ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#5595 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_in_dense#5595, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_798a6fa8493d424698f6291d7ce57bac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 7
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_fe003cccb27749809aa0c18f26534527(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12,v13)
        for v26 = 1:v12
            for v27 = 1:v13
                v0[v27,v26] |= (v1[v27,v26] * v2[])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v2,v9
    end
end)

# block kernel 8
# arguments: #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#5605 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_use_dense#5605, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_e7c48e3bca1b4567aa5440cfa5287c21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12,v13)
        for v26 = 1:v12
            for v27 = 1:v13
                v0[v27,v26] |= v1[v27,v26]
            end
        end
        v9[] := true
        return v2,v3,v1,v0,v9,v4,v5,v6,v7,v8
    end
end)

# block kernel 9
# arguments: #visited_stored#5606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_stored#5607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_est#5608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_use_dense#5605 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_use_dense#5605, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_587632e892d14346ac69912a5d8feb62(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min(((v0[] * v1[]) + (max(finch_size(v2,0),1) * max(finch_size(v2,1),1))),(finch_size(v3,0) * finch_size(v3,1)))
        v12[] := (v11[] > (0.1 * (finch_size(v3,0) * finch_size(v3,1))))
        return v4,v5,v2,v3,v12,v6,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#5605 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_use_dense#5605, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_d153eee26cbf4b51998d57d4cbb70357(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v26 = 1:v10
            for v27 = 1:v11
                v9[v27,v26] <<Finch.initwrite(false)>>= Finch.or(v0[v27,v26],v1[v27,v26])
            end
        end
        return v2,v3,v1,v9,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 11
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_571e5fd19173456abcb91bf230135cae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v11,v12)
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v1[v26,v25],false)
                    v0[v26,v25] |= v1[v26,v25]
                end
            end
        end
        return v2,v3,v1,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 12
# arguments: #visited_stored#5609 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#5605 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_use_dense#5605, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_676b6a24a5ee4c7a886eb266175de835(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v10,v6,v7,v8,v9,v1
    end
end)

# block kernel 13
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#5605 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_use_dense#5605, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_8ca7893035cc4cd9a20bd372244048a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v26 = 1:v10
            for v27 = 1:v11
                v9[v27,v26] <<Finch.initwrite(false)>>= v0[v27,v26]
            end
        end
        return v1,v2,v3,v9,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 14
# arguments: #visited_use_dense#5605 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, #visited_use_dense#5605, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_81a482fa970b48bbbe6e0fe9aa20c3f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v10,v0,v5,v6,v7,v8,v9
    end
end)

# block kernel 15
# arguments: #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#5622 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_est#5623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#5579_use_dense#5621 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5621, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6c984479012f4b5aa323e15b4983fd6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v1,1),finch_size(v2,0)),1)) * max(min(finch_size(v0,1),v3[]),1)),(finch_size(v4,0) * finch_size(v4,1)))
        v12[] := (v11[] > (0.1 * (finch_size(v4,0) * finch_size(v4,1))))
        return v4,v12,v5,v1,v0,v6,v2,v7,v8,v9,v10
    end
end)

# block kernel 16
# arguments: #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5621 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5621, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_8afd9d08ed47455ba62bfeee6c3d2cb8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[v29,v27]))
                    end
                end
            end
        end
        return v10,v3,v4,v0,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 17
# arguments: #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_a0f6f0fcd3f847238701b1684386cf93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= false
        for v26 = 1:v10
            for v27 = 1:v11
                if !isequal(v0[v27,v26],false)
                    for v28 = 1:v13
                        if !isequal(Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),!(v2[v28,v26])),false)
                            v9[v28,v26] |= Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),!(v2[v28,v26]))
                        end
                    end
                end
            end
        end
        return v3,v9,v0,v2,v4,v1,v5,v6,v7,v8
    end
end)

# block kernel 18
# arguments: ##frontier#5579_stored#5624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5621 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5621, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_59b5645c15d94c4d82a5ed1da6d9414b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v11,v1,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 19
# arguments: #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5621 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5621, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_c69127784d714f31a07f8663e78fa8b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                v10[v28,v27] <<Finch.initwrite(false)>>= v0[v28,v27]
            end
        end
        return v10,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 20
# arguments: ##frontier#5579_use_dense#5621 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_24f792141be94d488feb23b5be61bec5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 21
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_stored#5641 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#5626 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#5579_est#5627 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#5579_use_dense#5625 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5625, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_91ec53edb079441b96983e1899e46a83(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v1,1),finch_size(v2,0)),1)) * max(min((finch_size(v0,1) - v3[]),v4[]),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v13[] := (v12[] > (0.1 * (finch_size(v5,0) * finch_size(v5,1))))
        return v5,v13,v6,v1,v7,v8,v2,v9,v10,v11,v0
    end
end)

# block kernel 22
# arguments: #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5625 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5625, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_34b5184b57bc40048ed61f9bd35f3224(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[Finch.follow(v29),v27]))
                    end
                end
            end
        end
        return v10,v3,v4,v0,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 23
# arguments: #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_cd520ce3e23941e9b7d7f2893959a996(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= false
        for v26 = 1:v10
            for v27 = 1:v11
                if !isequal(v0[v27,v26],false)
                    for v28 = 1:v13
                        if !isequal(Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),!(v2[Finch.follow(v28),v26])),false)
                            v9[v28,v26] |= Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),!(v2[Finch.follow(v28),v26]))
                        end
                    end
                end
            end
        end
        return v3,v9,v0,v4,v5,v1,v6,v7,v8,v2
    end
end)

# block kernel 24
# arguments: ##frontier#5579_stored#5628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5625 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5625, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_59b5645c15d94c4d82a5ed1da6d9414b

# block kernel 25
# arguments: #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5625 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5625, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_c69127784d714f31a07f8663e78fa8b6

# block kernel 26
# arguments: ##frontier#5579_use_dense#5625 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_24f792141be94d488feb23b5be61bec5

# block kernel 27
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_a517abb0e7e34375b2d7adf3d9c3c00b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12,v13)
        for v26 = 1:v12
            for v27 = 1:v13
                v0[v27,v26] |= (v1[v27,v26] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v0,v2,v9
    end
end)

# block kernel 28
# arguments: #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#5610 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_use_dense#5610, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_180506c92b654d0b82bf90829e2ea626(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12,v13)
        for v26 = 1:v12
            for v27 = 1:v13
                v0[v27,v26] |= v1[v27,v26]
            end
        end
        v9[] := true
        return v2,v3,v4,v0,v9,v5,v1,v6,v7,v8
    end
end)

# block kernel 29
# arguments: #visited_stored#5613 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_stored#5614 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#5611 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#5612 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_est#5615 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_use_dense#5610 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_use_dense#5610, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_000695722c194fb4ae91e6a993fafb3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(((v0[] * v1[]) + (max(v2[],1) * max(v3[],1))),(finch_size(v4,0) * finch_size(v4,1)))
        v14[] := (v13[] > (0.1 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v6,v7,v4,v14,v8,v9,v10,v11,v12
    end
end)

# block kernel 30
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#5610 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_use_dense#5610, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_488f6dfe116145b8abdafd5e4d623386(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v26 = 1:v10
            for v27 = 1:v11
                v9[v27,v26] <<Finch.initwrite(false)>>= Finch.or(v0[v27,v26],v1[v27,v26])
            end
        end
        return v2,v3,v4,v9,v5,v6,v1,v7,v8,v0
    end
end)

# block kernel 31
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_5051019c6f2b4368a63e1761647fdada(v0,v1,v2,v3,v4,v5,v6,v7,v8,v11,v12)
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v1[v26,v25],false)
                    v0[v26,v25] |= v1[v26,v25]
                end
            end
        end
        return v2,v3,v4,v5,v6,v1,v7,v8,v0
    end
end)

# block kernel 32
# arguments: #visited_stored#5616 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#5610 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_use_dense#5610, G, frontier, level, level_idx, visited
# reuses kernel_676b6a24a5ee4c7a886eb266175de835

# block kernel 33
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#5610 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_use_dense#5610, G, frontier, level, level_idx, visited
# reuses kernel_8ca7893035cc4cd9a20bd372244048a4

# block kernel 34
# arguments: #visited_use_dense#5610 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, #visited_use_dense#5610, G, frontier, level, level_idx, visited
# reuses kernel_81a482fa970b48bbbe6e0fe9aa20c3f8

# block kernel 35
# arguments: #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#5630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#5631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#5632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_est#5633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#5579_use_dense#5629 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5629, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b41f61e54c224f1eb93f415ef2815069(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(((max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(finch_size(v0,1),v4[]),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v14[] := (v13[] > (0.1 * (finch_size(v5,0) * finch_size(v5,1))))
        return v5,v14,v6,v7,v0,v8,v3,v9,v10,v11,v12
    end
end)

# block kernel 36
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5629 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5629, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_81e2f71249e3420eb2ddd2f882d01638(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[v29,v27]))
                    end
                end
            end
        end
        return v10,v3,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 37
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_fb9bf0cb1bb341cd9fbe9e087f216d1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= false
        for v26 = 1:v10
            for v27 = 1:v11
                if !isequal(v0[v27,v26],false)
                    for v28 = 1:v13
                        if !isequal(Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),!(v2[v28,v26])),false)
                            v9[v28,v26] |= Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),!(v2[v28,v26]))
                        end
                    end
                end
            end
        end
        return v3,v9,v4,v2,v5,v1,v0,v6,v7,v8
    end
end)

# block kernel 38
# arguments: ##frontier#5579_stored#5634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5629 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5629, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_59b5645c15d94c4d82a5ed1da6d9414b

# block kernel 39
# arguments: #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5629 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5629, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_c69127784d714f31a07f8663e78fa8b6

# block kernel 40
# arguments: ##frontier#5579_use_dense#5629 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_24f792141be94d488feb23b5be61bec5

# block kernel 41
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#5636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#5637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_stored#5642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#5638 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#5579_est#5639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#5579_use_dense#5635 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5635, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b790a3c6d0b14509b7e415d6c127ba58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min((finch_size(v0,1) - v4[]),v5[]),1)),(finch_size(v6,0) * finch_size(v6,1)))
        v15[] := (v14[] > (0.1 * (finch_size(v6,0) * finch_size(v6,1))))
        return v6,v15,v7,v8,v9,v10,v3,v11,v12,v13,v0
    end
end)

# block kernel 42
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5635 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5635, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_e6797b9b016a4be9ace2d1e46fb94bec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[Finch.follow(v29),v27]))
                    end
                end
            end
        end
        return v10,v3,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 43
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_55baac36e66f4695ad00c06b39e4366f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= false
        for v26 = 1:v10
            for v27 = 1:v11
                if !isequal(v0[v27,v26],false)
                    for v28 = 1:v13
                        if !isequal(Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),!(v2[Finch.follow(v28),v26])),false)
                            v9[v28,v26] |= Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),!(v2[Finch.follow(v28),v26]))
                        end
                    end
                end
            end
        end
        return v3,v9,v4,v5,v6,v1,v0,v7,v8,v2
    end
end)

# block kernel 44
# arguments: ##frontier#5579_stored#5640 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5635 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5635, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_59b5645c15d94c4d82a5ed1da6d9414b

# block kernel 45
# arguments: #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_use_dense#5635 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_use_dense#5635, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_c69127784d714f31a07f8663e78fa8b6

# block kernel 46
# arguments: ##frontier#5579_use_dense#5635 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_24f792141be94d488feb23b5be61bec5

# block kernel 47
# arguments: ##frontier#5579_stored#5597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#5579_stored#5598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_est#5599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#5596 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_use_dense#5596, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c88980eb33ac468fa5d975fff581b3a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min((max(v0[],1) * max(v1[],1)),(finch_size(v2,0) * finch_size(v2,1)))
        v14[] := (v13[] > (0.1 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v2,v14,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 48
# arguments: ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#5596 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_use_dense#5596, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_35cfefe8b2e84615b341dd7a0cfd3543(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v0,v1,v2,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 49
# arguments: ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_d31befa5ecc94353a66fa9a6c9350447(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    v10[v28,v27] <<Finch.initwrite(false)>>= v0[v28,v27]
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 50
# arguments: #frontier_stored#5600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#5596 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_use_dense#5596, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f456fc35787c46a3940dac18ae6037c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v12,v6,v7,v8,v1,v9,v10,v11
    end
end)

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#5596 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_use_dense#5596, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_8db11f6ab70c40178c34d50090df464f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v1,v2,v3,v11,v4,v5,v6,v7,v0,v8,v9,v10
    end
end)

# block kernel 52
# arguments: ##frontier#5579_stored#5597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#5579_stored#5598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_est#5599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#5596 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_use_dense#5596, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_c88980eb33ac468fa5d975fff581b3a4

# block kernel 53
# arguments: #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_use_dense#5596 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_use_dense#5596, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_3a9b9282c52e48c5a17b51653c0df3ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v1,v2,v0,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 54
# arguments: #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_547c357a4e8a496fa00245eba018e427(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    v10[v28,v27] <<Finch.initwrite(false)>>= v0[v28,v27]
                end
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 55
# arguments: #frontier_stored#5600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#5596 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_use_dense#5596, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_f456fc35787c46a3940dac18ae6037c6

# block kernel 56
# arguments: #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_use_dense#5596 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_use_dense#5596, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
# reuses kernel_3a9b9282c52e48c5a17b51653c0df3ea

# block kernel 57
# arguments: #frontier_use_dense#5596 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#5595 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_in_dense#5595, #frontier_use_dense#5596, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2ef04480d7434cc0b1dd2d9abd426935(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v12,v0,v6,v7,v8,v9,v10,v1,v11
    end
end)

# block kernel 58
# arguments: #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#5595 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_in_dense#5595, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_4c59ee7281c641ea836014cb3f7eb5b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                v12[] |= v0[v30,v29]
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v12,v11
    end
end)

# block kernel 59
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_alt#5617 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#5579_in_dense#5620 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#5579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5592 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#5595 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#5601 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#5604 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#5579_alt#5617, ##frontier#5579_in_dense#5620, #frontier#5579, #frontier_alt#5592, #frontier_in_dense#5595, #visited_alt#5601, #visited_in_dense#5604, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_21d442724d1b4c99b8639d9783043539(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                v12[] |= v0[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v12,v11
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
    local _init_arg_5582, _init_arg_5583, level, _init_arg_5584, _init_arg_5585, visited, frontier, level_idx, nonempty, _init_arg_5586, _init_arg_5587, _frontier_5579, _init_arg_5593, _init_arg_5594, _frontier_alt_5592, _frontier_in_dense_5595, _init_arg_5602, _init_arg_5603, _visited_alt_5601, _visited_in_dense_5604, _init_arg_5618, _init_arg_5619, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _visited_use_dense_5605, _visited_stored_5606, _visited_stored_5607, _visited_est_5608, _visited_stored_5609, _G_stored_5622, __frontier_5579_est_5623, __frontier_5579_use_dense_5621, __frontier_5579_stored_5624, _visited_stored_5641, _G_stored_5626, __frontier_5579_est_5627, __frontier_5579_use_dense_5625, __frontier_5579_stored_5628, _visited_use_dense_5610, _frontier_stored_5611, _frontier_stored_5612, _visited_stored_5613, _visited_stored_5614, _visited_est_5615, _visited_stored_5616, _frontier_stored_5630, _frontier_stored_5631, _G_stored_5632, __frontier_5579_est_5633, __frontier_5579_use_dense_5629, __frontier_5579_stored_5634, _visited_stored_5642, _frontier_stored_5636, _frontier_stored_5637, _G_stored_5638, __frontier_5579_est_5639, __frontier_5579_use_dense_5635, __frontier_5579_stored_5640, __frontier_5579_stored_5597, __frontier_5579_stored_5598, _frontier_est_5599, _frontier_use_dense_5596, _frontier_stored_5600
    glam_args = (G, S, )
    _init_arg_5582 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_5583 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_5582, _init_arg_5583, G, S, ) = kernel_ff94246209af4330a5c1c38656fbc3c2(S, G, _init_arg_5582, _init_arg_5583)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_5582[]) * Int(_init_arg_5583[]))), Int(_init_arg_5583[])), Int(_init_arg_5582[])))
    _init_arg_5582 = glam_release!(_init_arg_5582, glam_args)
    _init_arg_5583 = glam_release!(_init_arg_5583, glam_args)
    _init_arg_5584 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_5585 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_5584, _init_arg_5585, G, S, level, ) = kernel_99a9dbe343f84b0ca5943994cf73a0ac(S, G, level, _init_arg_5584, _init_arg_5585)
    visited = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_5584[]) * Int(_init_arg_5585[]))), Int(_init_arg_5585[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_5584[]) + 1)), zeros(Bool, Int(_init_arg_5584[]) * Int(_init_arg_5585[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_5584[])))
    _init_arg_5584 = glam_release!(_init_arg_5584, glam_args)
    _init_arg_5585 = glam_release!(_init_arg_5585, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_5586 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_5587 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_5586, _init_arg_5587, G, frontier, level, level_idx, nonempty, visited, ) = kernel_3b162ef2f8e34f359e79f58aff3c4079(S, G, level, visited, frontier, level_idx, nonempty, _init_arg_5586, _init_arg_5587, finch_size(S, 0), finch_size(S, 1), finch_size(frontier, 0), finch_size(frontier, 1))
    _frontier_5579 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_5586[]) * Int(_init_arg_5587[]))), Int(_init_arg_5587[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_5586[]) + 1)), zeros(Bool, Int(_init_arg_5586[]) * Int(_init_arg_5587[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_5586[])))
    _init_arg_5586 = glam_release!(_init_arg_5586, glam_args)
    _init_arg_5587 = glam_release!(_init_arg_5587, glam_args)
    _init_arg_5593 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_5594 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_5579, _init_arg_5593, _init_arg_5594, G, frontier, level, level_idx, nonempty, visited, ) = kernel_f10c60964c7141f9abffbb0ef86ce9a1(frontier, _frontier_5579, G, level, level_idx, nonempty, visited, _init_arg_5593, _init_arg_5594)
    _frontier_alt_5592 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_5593[]) * Int(_init_arg_5594[]))), Int(_init_arg_5594[])), Int(_init_arg_5593[])))
    _init_arg_5593 = glam_release!(_init_arg_5593, glam_args)
    _init_arg_5594 = glam_release!(_init_arg_5594, glam_args)
    _frontier_in_dense_5595 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_5602 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_5603 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_5579, _frontier_alt_5592, _frontier_in_dense_5595, _init_arg_5602, _init_arg_5603, G, frontier, level, level_idx, nonempty, visited, ) = kernel_39d3ea74d6d84380b5455fd4997a1687(visited, _frontier_5579, _frontier_alt_5592, G, frontier, level, level_idx, nonempty, _frontier_in_dense_5595, _init_arg_5602, _init_arg_5603)
    _visited_alt_5601 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_5602[]) * Int(_init_arg_5603[]))), Int(_init_arg_5603[])), Int(_init_arg_5602[])))
    _init_arg_5602 = glam_release!(_init_arg_5602, glam_args)
    _init_arg_5603 = glam_release!(_init_arg_5603, glam_args)
    _visited_in_dense_5604 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_5618 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_5619 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_5579, _frontier_alt_5592, _frontier_in_dense_5595, _init_arg_5618, _init_arg_5619, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, nonempty, visited, ) = kernel_c33017961be24dcb9ae1ea0b0bf88f67(_frontier_5579, _frontier_alt_5592, _frontier_in_dense_5595, _visited_alt_5601, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_5604, _init_arg_5618, _init_arg_5619)
    __frontier_5579_alt_5617 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_5618[]) * Int(_init_arg_5619[]))), Int(_init_arg_5619[])), Int(_init_arg_5618[])))
    _init_arg_5618 = glam_release!(_init_arg_5618, glam_args)
    _init_arg_5619 = glam_release!(_init_arg_5619, glam_args)
    __frontier_5579_in_dense_5620 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_in_dense_5595, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, nonempty, visited, ) = kernel_798a6fa8493d424698f6291d7ce57bac(__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _frontier_in_dense_5595, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, nonempty, visited, __frontier_5579_in_dense_5620)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_5579_in_dense_5620 = glam_release!(__frontier_5579_in_dense_5620, glam_args)
        if _frontier_in_dense_5595[]
            _frontier_in_dense_5595 = glam_release!(_frontier_in_dense_5595, glam_args)
            (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_fe003cccb27749809aa0c18f26534527(level, _frontier_alt_5592, level_idx, __frontier_5579_alt_5617, _frontier_5579, _visited_alt_5601, _visited_in_dense_5604, G, frontier, visited, finch_size(_frontier_alt_5592, 0), finch_size(_frontier_alt_5592, 1))
            if _visited_in_dense_5604[]
                _visited_in_dense_5604 = glam_release!(_visited_in_dense_5604, glam_args)
                _visited_use_dense_5605 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_use_dense_5605, G, frontier, level, level_idx, visited, ) = kernel_e7c48e3bca1b4567aa5440cfa5287c21(_visited_alt_5601, _frontier_alt_5592, __frontier_5579_alt_5617, _frontier_5579, G, frontier, level, level_idx, visited, _visited_use_dense_5605, finch_size(_frontier_alt_5592, 0), finch_size(_frontier_alt_5592, 1))
            else
                _visited_in_dense_5604 = glam_release!(_visited_in_dense_5604, glam_args)
                _visited_stored_5606 = glam_dimension_size(visited, 0)
                _visited_stored_5607 = glam_dimension_size(visited, 1)
                _visited_est_5608 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _visited_use_dense_5605 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_use_dense_5605, G, frontier, level, level_idx, visited, ) = kernel_587632e892d14346ac69912a5d8feb62(_visited_stored_5606, _visited_stored_5607, _frontier_alt_5592, _visited_alt_5601, __frontier_5579_alt_5617, _frontier_5579, G, frontier, level, level_idx, visited, _visited_est_5608, _visited_use_dense_5605)
                _visited_est_5608 = glam_release!(_visited_est_5608, glam_args)
                _visited_stored_5606 = glam_release!(_visited_stored_5606, glam_args)
                _visited_stored_5607 = glam_release!(_visited_stored_5607, glam_args)
                if _visited_use_dense_5605[]
                    _visited_alt_5601 = glam_release!(_visited_alt_5601, glam_args)
                    _visited_alt_5601 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(visited, 0), finch_size(visited, 1), ))
                    (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_use_dense_5605, G, frontier, level, level_idx, visited, ) = kernel_d153eee26cbf4b51998d57d4cbb70357(visited, _frontier_alt_5592, __frontier_5579_alt_5617, _frontier_5579, _visited_use_dense_5605, G, frontier, level, level_idx, _visited_alt_5601, finch_size(visited, 0), finch_size(visited, 1))
                else
                    (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, G, frontier, level, level_idx, visited, ) = kernel_571e5fd19173456abcb91bf230135cae(visited, _frontier_alt_5592, __frontier_5579_alt_5617, _frontier_5579, _visited_alt_5601, G, frontier, level, level_idx, finch_size(_frontier_alt_5592, 0), finch_size(_frontier_alt_5592, 1))
                    _visited_use_dense_5605 = glam_release!(_visited_use_dense_5605, glam_args)
                    _visited_stored_5609 = glam_dimension_size(visited, 1)
                    _visited_use_dense_5605 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_use_dense_5605, G, frontier, level, level_idx, visited, ) = kernel_676b6a24a5ee4c7a886eb266175de835(_visited_stored_5609, visited, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, G, frontier, level, level_idx, _visited_use_dense_5605)
                    _visited_stored_5609 = glam_release!(_visited_stored_5609, glam_args)
                    if _visited_use_dense_5605[]
                        _visited_alt_5601 = glam_release!(_visited_alt_5601, glam_args)
                        _visited_alt_5601 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_use_dense_5605, G, frontier, level, level_idx, visited, ) = kernel_8ca7893035cc4cd9a20bd372244048a4(visited, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_use_dense_5605, G, frontier, level, level_idx, _visited_alt_5601, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
            end
            _visited_in_dense_5604 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, _visited_use_dense_5605, G, frontier, level, level_idx, visited, ) = kernel_81a482fa970b48bbbe6e0fe9aa20c3f8(_visited_use_dense_5605, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, G, frontier, level, level_idx, visited, _visited_in_dense_5604)
            if _visited_use_dense_5605[]
                _visited_use_dense_5605 = glam_release!(_visited_use_dense_5605, glam_args)
                _G_stored_5622 = glam_dimension_size(G, 1)
                __frontier_5579_est_5623 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_5579_use_dense_5621 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, __frontier_5579_use_dense_5621, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_6c984479012f4b5aa323e15b4983fd6f(_visited_alt_5601, _frontier_alt_5592, G, _G_stored_5622, __frontier_5579_alt_5617, _frontier_5579, _visited_in_dense_5604, frontier, level, level_idx, visited, __frontier_5579_est_5623, __frontier_5579_use_dense_5621)
                __frontier_5579_est_5623 = glam_release!(__frontier_5579_est_5623, glam_args)
                _G_stored_5622 = glam_release!(_G_stored_5622, glam_args)
                if __frontier_5579_use_dense_5621[]
                    __frontier_5579_alt_5617 = glam_release!(__frontier_5579_alt_5617, glam_args)
                    __frontier_5579_alt_5617 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_5592, 0), finch_size(G, 1), ))
                    (__frontier_5579_alt_5617, __frontier_5579_use_dense_5621, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_8afd9d08ed47455ba62bfeee6c3d2cb8(_frontier_alt_5592, G, _visited_alt_5601, __frontier_5579_use_dense_5621, _frontier_5579, _visited_in_dense_5604, frontier, level, level_idx, visited, __frontier_5579_alt_5617, finch_size(_frontier_alt_5592, 0), finch_size(_frontier_alt_5592, 1), finch_size(G, 1))
                else
                    _frontier_5579 = glam_release!(_frontier_5579, glam_args)
                    _frontier_5579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_5592, 0), finch_size(G, 1), ))
                    (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_a0f6f0fcd3f847238701b1684386cf93(_frontier_alt_5592, G, _visited_alt_5601, __frontier_5579_alt_5617, _visited_in_dense_5604, frontier, level, level_idx, visited, _frontier_5579, finch_size(_frontier_alt_5592, 0), finch_size(_frontier_alt_5592, 1), finch_size(G, 1))
                    __frontier_5579_use_dense_5621 = glam_release!(__frontier_5579_use_dense_5621, glam_args)
                    __frontier_5579_stored_5624 = glam_dimension_size(_frontier_5579, 1)
                    __frontier_5579_use_dense_5621 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_5579_alt_5617, __frontier_5579_use_dense_5621, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_59b5645c15d94c4d82a5ed1da6d9414b(__frontier_5579_stored_5624, _frontier_5579, __frontier_5579_alt_5617, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_use_dense_5621)
                    __frontier_5579_stored_5624 = glam_release!(__frontier_5579_stored_5624, glam_args)
                    if __frontier_5579_use_dense_5621[]
                        __frontier_5579_alt_5617 = glam_release!(__frontier_5579_alt_5617, glam_args)
                        __frontier_5579_alt_5617 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1), ))
                        (__frontier_5579_alt_5617, __frontier_5579_use_dense_5621, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_c69127784d714f31a07f8663e78fa8b6(_frontier_5579, __frontier_5579_use_dense_5621, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_alt_5617, finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1))
                    end
                end
                __frontier_5579_in_dense_5620 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_24f792141be94d488feb23b5be61bec5(__frontier_5579_use_dense_5621, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_in_dense_5620)
                __frontier_5579_use_dense_5621 = glam_release!(__frontier_5579_use_dense_5621, glam_args)
            else
                _visited_use_dense_5605 = glam_release!(_visited_use_dense_5605, glam_args)
                _visited_stored_5641 = glam_dimension_size(visited, 1)
                _G_stored_5626 = glam_dimension_size(G, 1)
                __frontier_5579_est_5627 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_5579_use_dense_5625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, __frontier_5579_use_dense_5625, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_91ec53edb079441b96983e1899e46a83(visited, _frontier_alt_5592, G, _visited_stored_5641, _G_stored_5626, __frontier_5579_alt_5617, _frontier_5579, _visited_alt_5601, _visited_in_dense_5604, frontier, level, level_idx, __frontier_5579_est_5627, __frontier_5579_use_dense_5625)
                __frontier_5579_est_5627 = glam_release!(__frontier_5579_est_5627, glam_args)
                _G_stored_5626 = glam_release!(_G_stored_5626, glam_args)
                _visited_stored_5641 = glam_release!(_visited_stored_5641, glam_args)
                if __frontier_5579_use_dense_5625[]
                    __frontier_5579_alt_5617 = glam_release!(__frontier_5579_alt_5617, glam_args)
                    __frontier_5579_alt_5617 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_5592, 0), finch_size(G, 1), ))
                    (__frontier_5579_alt_5617, __frontier_5579_use_dense_5625, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_34b5184b57bc40048ed61f9bd35f3224(_frontier_alt_5592, G, visited, __frontier_5579_use_dense_5625, _frontier_5579, _visited_alt_5601, _visited_in_dense_5604, frontier, level, level_idx, __frontier_5579_alt_5617, finch_size(_frontier_alt_5592, 0), finch_size(_frontier_alt_5592, 1), finch_size(G, 1))
                else
                    _frontier_5579 = glam_release!(_frontier_5579, glam_args)
                    _frontier_5579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_5592, 0), finch_size(G, 1), ))
                    (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_cd520ce3e23941e9b7d7f2893959a996(_frontier_alt_5592, G, visited, __frontier_5579_alt_5617, _visited_alt_5601, _visited_in_dense_5604, frontier, level, level_idx, _frontier_5579, finch_size(_frontier_alt_5592, 0), finch_size(_frontier_alt_5592, 1), finch_size(G, 1))
                    __frontier_5579_use_dense_5625 = glam_release!(__frontier_5579_use_dense_5625, glam_args)
                    __frontier_5579_stored_5628 = glam_dimension_size(_frontier_5579, 1)
                    __frontier_5579_use_dense_5625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_5579_alt_5617, __frontier_5579_use_dense_5625, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_59b5645c15d94c4d82a5ed1da6d9414b(__frontier_5579_stored_5628, _frontier_5579, __frontier_5579_alt_5617, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_use_dense_5625)
                    __frontier_5579_stored_5628 = glam_release!(__frontier_5579_stored_5628, glam_args)
                    if __frontier_5579_use_dense_5625[]
                        __frontier_5579_alt_5617 = glam_release!(__frontier_5579_alt_5617, glam_args)
                        __frontier_5579_alt_5617 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1), ))
                        (__frontier_5579_alt_5617, __frontier_5579_use_dense_5625, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_c69127784d714f31a07f8663e78fa8b6(_frontier_5579, __frontier_5579_use_dense_5625, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_alt_5617, finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1))
                    end
                end
                __frontier_5579_in_dense_5620 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_24f792141be94d488feb23b5be61bec5(__frontier_5579_use_dense_5625, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_in_dense_5620)
                __frontier_5579_use_dense_5625 = glam_release!(__frontier_5579_use_dense_5625, glam_args)
            end
        else
            _frontier_in_dense_5595 = glam_release!(_frontier_in_dense_5595, glam_args)
            (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_a517abb0e7e34375b2d7adf3d9c3c00b(level, frontier, level_idx, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, visited, finch_size(frontier, 0), finch_size(frontier, 1))
            if _visited_in_dense_5604[]
                _visited_in_dense_5604 = glam_release!(_visited_in_dense_5604, glam_args)
                _visited_use_dense_5610 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_use_dense_5610, G, frontier, level, level_idx, visited, ) = kernel_180506c92b654d0b82bf90829e2ea626(_visited_alt_5601, frontier, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, G, level, level_idx, visited, _visited_use_dense_5610, finch_size(frontier, 0), finch_size(frontier, 1))
            else
                _visited_in_dense_5604 = glam_release!(_visited_in_dense_5604, glam_args)
                _frontier_stored_5611 = glam_dimension_size(frontier, 0)
                _frontier_stored_5612 = glam_dimension_size(frontier, 1)
                _visited_stored_5613 = glam_dimension_size(visited, 0)
                _visited_stored_5614 = glam_dimension_size(visited, 1)
                _visited_est_5615 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _visited_use_dense_5610 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_use_dense_5610, G, frontier, level, level_idx, visited, ) = kernel_000695722c194fb4ae91e6a993fafb3d(_visited_stored_5613, _visited_stored_5614, _frontier_stored_5611, _frontier_stored_5612, _visited_alt_5601, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, G, frontier, level, level_idx, visited, _visited_est_5615, _visited_use_dense_5610)
                _frontier_stored_5611 = glam_release!(_frontier_stored_5611, glam_args)
                _frontier_stored_5612 = glam_release!(_frontier_stored_5612, glam_args)
                _visited_est_5615 = glam_release!(_visited_est_5615, glam_args)
                _visited_stored_5613 = glam_release!(_visited_stored_5613, glam_args)
                _visited_stored_5614 = glam_release!(_visited_stored_5614, glam_args)
                if _visited_use_dense_5610[]
                    _visited_alt_5601 = glam_release!(_visited_alt_5601, glam_args)
                    _visited_alt_5601 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(visited, 0), finch_size(visited, 1), ))
                    (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_use_dense_5610, G, frontier, level, level_idx, visited, ) = kernel_488f6dfe116145b8abdafd5e4d623386(visited, frontier, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_use_dense_5610, G, level, level_idx, _visited_alt_5601, finch_size(visited, 0), finch_size(visited, 1))
                else
                    (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, G, frontier, level, level_idx, visited, ) = kernel_5051019c6f2b4368a63e1761647fdada(visited, frontier, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, G, level, level_idx, finch_size(frontier, 0), finch_size(frontier, 1))
                    _visited_use_dense_5610 = glam_release!(_visited_use_dense_5610, glam_args)
                    _visited_stored_5616 = glam_dimension_size(visited, 1)
                    _visited_use_dense_5610 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_use_dense_5610, G, frontier, level, level_idx, visited, ) = kernel_676b6a24a5ee4c7a886eb266175de835(_visited_stored_5616, visited, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, G, frontier, level, level_idx, _visited_use_dense_5610)
                    _visited_stored_5616 = glam_release!(_visited_stored_5616, glam_args)
                    if _visited_use_dense_5610[]
                        _visited_alt_5601 = glam_release!(_visited_alt_5601, glam_args)
                        _visited_alt_5601 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_use_dense_5610, G, frontier, level, level_idx, visited, ) = kernel_8ca7893035cc4cd9a20bd372244048a4(visited, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_use_dense_5610, G, frontier, level, level_idx, _visited_alt_5601, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
            end
            _visited_in_dense_5604 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, _visited_use_dense_5610, G, frontier, level, level_idx, visited, ) = kernel_81a482fa970b48bbbe6e0fe9aa20c3f8(_visited_use_dense_5610, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, G, frontier, level, level_idx, visited, _visited_in_dense_5604)
            if _visited_use_dense_5610[]
                _visited_use_dense_5610 = glam_release!(_visited_use_dense_5610, glam_args)
                _frontier_stored_5630 = glam_dimension_size(frontier, 0)
                _frontier_stored_5631 = glam_dimension_size(frontier, 1)
                _G_stored_5632 = glam_dimension_size(G, 1)
                __frontier_5579_est_5633 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_5579_use_dense_5629 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, __frontier_5579_use_dense_5629, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_b41f61e54c224f1eb93f415ef2815069(_visited_alt_5601, _frontier_stored_5630, _frontier_stored_5631, G, _G_stored_5632, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_in_dense_5604, frontier, level, level_idx, visited, __frontier_5579_est_5633, __frontier_5579_use_dense_5629)
                __frontier_5579_est_5633 = glam_release!(__frontier_5579_est_5633, glam_args)
                _G_stored_5632 = glam_release!(_G_stored_5632, glam_args)
                _frontier_stored_5630 = glam_release!(_frontier_stored_5630, glam_args)
                _frontier_stored_5631 = glam_release!(_frontier_stored_5631, glam_args)
                if __frontier_5579_use_dense_5629[]
                    __frontier_5579_alt_5617 = glam_release!(__frontier_5579_alt_5617, glam_args)
                    __frontier_5579_alt_5617 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_5579_alt_5617, __frontier_5579_use_dense_5629, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_81e2f71249e3420eb2ddd2f882d01638(frontier, G, _visited_alt_5601, __frontier_5579_use_dense_5629, _frontier_5579, _frontier_alt_5592, _visited_in_dense_5604, level, level_idx, visited, __frontier_5579_alt_5617, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                else
                    _frontier_5579 = glam_release!(_frontier_5579, glam_args)
                    _frontier_5579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_fb9bf0cb1bb341cd9fbe9e087f216d1f(frontier, G, _visited_alt_5601, __frontier_5579_alt_5617, _frontier_alt_5592, _visited_in_dense_5604, level, level_idx, visited, _frontier_5579, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_5579_use_dense_5629 = glam_release!(__frontier_5579_use_dense_5629, glam_args)
                    __frontier_5579_stored_5634 = glam_dimension_size(_frontier_5579, 1)
                    __frontier_5579_use_dense_5629 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_5579_alt_5617, __frontier_5579_use_dense_5629, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_59b5645c15d94c4d82a5ed1da6d9414b(__frontier_5579_stored_5634, _frontier_5579, __frontier_5579_alt_5617, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_use_dense_5629)
                    __frontier_5579_stored_5634 = glam_release!(__frontier_5579_stored_5634, glam_args)
                    if __frontier_5579_use_dense_5629[]
                        __frontier_5579_alt_5617 = glam_release!(__frontier_5579_alt_5617, glam_args)
                        __frontier_5579_alt_5617 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1), ))
                        (__frontier_5579_alt_5617, __frontier_5579_use_dense_5629, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_c69127784d714f31a07f8663e78fa8b6(_frontier_5579, __frontier_5579_use_dense_5629, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_alt_5617, finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1))
                    end
                end
                __frontier_5579_in_dense_5620 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_24f792141be94d488feb23b5be61bec5(__frontier_5579_use_dense_5629, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_in_dense_5620)
                __frontier_5579_use_dense_5629 = glam_release!(__frontier_5579_use_dense_5629, glam_args)
            else
                _visited_use_dense_5610 = glam_release!(_visited_use_dense_5610, glam_args)
                _visited_stored_5642 = glam_dimension_size(visited, 1)
                _frontier_stored_5636 = glam_dimension_size(frontier, 0)
                _frontier_stored_5637 = glam_dimension_size(frontier, 1)
                _G_stored_5638 = glam_dimension_size(G, 1)
                __frontier_5579_est_5639 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_5579_use_dense_5635 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, __frontier_5579_use_dense_5635, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_b790a3c6d0b14509b7e415d6c127ba58(visited, _frontier_stored_5636, _frontier_stored_5637, G, _visited_stored_5642, _G_stored_5638, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, frontier, level, level_idx, __frontier_5579_est_5639, __frontier_5579_use_dense_5635)
                __frontier_5579_est_5639 = glam_release!(__frontier_5579_est_5639, glam_args)
                _G_stored_5638 = glam_release!(_G_stored_5638, glam_args)
                _frontier_stored_5636 = glam_release!(_frontier_stored_5636, glam_args)
                _frontier_stored_5637 = glam_release!(_frontier_stored_5637, glam_args)
                _visited_stored_5642 = glam_release!(_visited_stored_5642, glam_args)
                if __frontier_5579_use_dense_5635[]
                    __frontier_5579_alt_5617 = glam_release!(__frontier_5579_alt_5617, glam_args)
                    __frontier_5579_alt_5617 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_5579_alt_5617, __frontier_5579_use_dense_5635, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_e6797b9b016a4be9ace2d1e46fb94bec(frontier, G, visited, __frontier_5579_use_dense_5635, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, level, level_idx, __frontier_5579_alt_5617, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                else
                    _frontier_5579 = glam_release!(_frontier_5579, glam_args)
                    _frontier_5579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_55baac36e66f4695ad00c06b39e4366f(frontier, G, visited, __frontier_5579_alt_5617, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, level, level_idx, _frontier_5579, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_5579_use_dense_5635 = glam_release!(__frontier_5579_use_dense_5635, glam_args)
                    __frontier_5579_stored_5640 = glam_dimension_size(_frontier_5579, 1)
                    __frontier_5579_use_dense_5635 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_5579_alt_5617, __frontier_5579_use_dense_5635, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_59b5645c15d94c4d82a5ed1da6d9414b(__frontier_5579_stored_5640, _frontier_5579, __frontier_5579_alt_5617, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_use_dense_5635)
                    __frontier_5579_stored_5640 = glam_release!(__frontier_5579_stored_5640, glam_args)
                    if __frontier_5579_use_dense_5635[]
                        __frontier_5579_alt_5617 = glam_release!(__frontier_5579_alt_5617, glam_args)
                        __frontier_5579_alt_5617 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1), ))
                        (__frontier_5579_alt_5617, __frontier_5579_use_dense_5635, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_c69127784d714f31a07f8663e78fa8b6(_frontier_5579, __frontier_5579_use_dense_5635, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_alt_5617, finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1))
                    end
                end
                __frontier_5579_in_dense_5620 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_24f792141be94d488feb23b5be61bec5(__frontier_5579_use_dense_5635, __frontier_5579_alt_5617, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, __frontier_5579_in_dense_5620)
                __frontier_5579_use_dense_5635 = glam_release!(__frontier_5579_use_dense_5635, glam_args)
            end
        end
        if __frontier_5579_in_dense_5620[]
            __frontier_5579_stored_5597 = glam_dimension_size(__frontier_5579_alt_5617, 0)
            __frontier_5579_stored_5598 = glam_dimension_size(__frontier_5579_alt_5617, 1)
            _frontier_est_5599 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_5596 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_c88980eb33ac468fa5d975fff581b3a4(__frontier_5579_stored_5597, __frontier_5579_stored_5598, _frontier_alt_5592, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, _frontier_est_5599, _frontier_use_dense_5596)
            __frontier_5579_stored_5597 = glam_release!(__frontier_5579_stored_5597, glam_args)
            __frontier_5579_stored_5598 = glam_release!(__frontier_5579_stored_5598, glam_args)
            _frontier_est_5599 = glam_release!(_frontier_est_5599, glam_args)
            if _frontier_use_dense_5596[]
                _frontier_alt_5592 = glam_release!(_frontier_alt_5592, glam_args)
                _frontier_alt_5592 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_5579_alt_5617, 0), finch_size(__frontier_5579_alt_5617, 1), ))
                (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_35cfefe8b2e84615b341dd7a0cfd3543(__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, _frontier_alt_5592, finch_size(__frontier_5579_alt_5617, 0), finch_size(__frontier_5579_alt_5617, 1))
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_5579_alt_5617, 0), finch_size(__frontier_5579_alt_5617, 1), ))
                (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_d31befa5ecc94353a66fa9a6c9350447(__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, level, level_idx, visited, frontier, finch_size(__frontier_5579_alt_5617, 0), finch_size(__frontier_5579_alt_5617, 1))
                _frontier_use_dense_5596 = glam_release!(_frontier_use_dense_5596, glam_args)
                _frontier_stored_5600 = glam_dimension_size(frontier, 1)
                _frontier_use_dense_5596 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_f456fc35787c46a3940dac18ae6037c6(_frontier_stored_5600, frontier, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, level, level_idx, visited, _frontier_use_dense_5596)
                _frontier_stored_5600 = glam_release!(_frontier_stored_5600, glam_args)
                if _frontier_use_dense_5596[]
                    _frontier_alt_5592 = glam_release!(_frontier_alt_5592, glam_args)
                    _frontier_alt_5592 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(frontier, 1), ))
                    (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_8db11f6ab70c40178c34d50090df464f(frontier, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, level, level_idx, visited, _frontier_alt_5592, finch_size(frontier, 0), finch_size(frontier, 1))
                end
            end
        else
            __frontier_5579_stored_5597 = glam_dimension_size(_frontier_5579, 0)
            __frontier_5579_stored_5598 = glam_dimension_size(_frontier_5579, 1)
            _frontier_est_5599 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_5596 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_c88980eb33ac468fa5d975fff581b3a4(__frontier_5579_stored_5597, __frontier_5579_stored_5598, _frontier_alt_5592, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, _frontier_est_5599, _frontier_use_dense_5596)
            __frontier_5579_stored_5597 = glam_release!(__frontier_5579_stored_5597, glam_args)
            __frontier_5579_stored_5598 = glam_release!(__frontier_5579_stored_5598, glam_args)
            _frontier_est_5599 = glam_release!(_frontier_est_5599, glam_args)
            if _frontier_use_dense_5596[]
                _frontier_alt_5592 = glam_release!(_frontier_alt_5592, glam_args)
                _frontier_alt_5592 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1), ))
                (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_3a9b9282c52e48c5a17b51653c0df3ea(_frontier_5579, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, _frontier_alt_5592, finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1))
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1), ))
                (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_547c357a4e8a496fa00245eba018e427(_frontier_5579, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, level, level_idx, visited, frontier, finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1))
                _frontier_use_dense_5596 = glam_release!(_frontier_use_dense_5596, glam_args)
                _frontier_stored_5600 = glam_dimension_size(frontier, 1)
                _frontier_use_dense_5596 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_f456fc35787c46a3940dac18ae6037c6(_frontier_stored_5600, frontier, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, level, level_idx, visited, _frontier_use_dense_5596)
                _frontier_stored_5600 = glam_release!(_frontier_stored_5600, glam_args)
                if _frontier_use_dense_5596[]
                    _frontier_alt_5592 = glam_release!(_frontier_alt_5592, glam_args)
                    _frontier_alt_5592 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1), ))
                    (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_3a9b9282c52e48c5a17b51653c0df3ea(_frontier_5579, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, _frontier_alt_5592, finch_size(_frontier_5579, 0), finch_size(_frontier_5579, 1))
                end
            end
        end
        _frontier_in_dense_5595 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_in_dense_5595, _frontier_use_dense_5596, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, ) = kernel_2ef04480d7434cc0b1dd2d9abd426935(_frontier_use_dense_5596, level_idx, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, visited, _frontier_in_dense_5595)
        if _frontier_use_dense_5596[]
            _frontier_use_dense_5596 = glam_release!(_frontier_use_dense_5596, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_in_dense_5595, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, nonempty, visited, ) = kernel_4c59ee7281c641ea836014cb3f7eb5b5(_frontier_alt_5592, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_in_dense_5595, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_5592, 0), finch_size(_frontier_alt_5592, 1))
        else
            _frontier_use_dense_5596 = glam_release!(_frontier_use_dense_5596, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_in_dense_5595, _visited_alt_5601, _visited_in_dense_5604, G, frontier, level, level_idx, nonempty, visited, ) = kernel_21d442724d1b4c99b8639d9783043539(frontier, __frontier_5579_alt_5617, __frontier_5579_in_dense_5620, _frontier_5579, _frontier_alt_5592, _frontier_in_dense_5595, _visited_alt_5601, _visited_in_dense_5604, G, level, level_idx, visited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_5579_alt_5617 = glam_release!(__frontier_5579_alt_5617, glam_args)
    _frontier_5579 = glam_release!(_frontier_5579, glam_args)
    _frontier_alt_5592 = glam_release!(_frontier_alt_5592, glam_args)
    _visited_alt_5601 = glam_release!(_visited_alt_5601, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    visited = glam_release!(visited, glam_args)
    if _frontier_in_dense_5595[]
        _frontier_in_dense_5595 = glam_release!(_frontier_in_dense_5595, glam_args)
    else
        _frontier_in_dense_5595 = glam_release!(_frontier_in_dense_5595, glam_args)
    end
    if _visited_in_dense_5604[]
        _visited_in_dense_5604 = glam_release!(_visited_in_dense_5604, glam_args)
    else
        _visited_in_dense_5604 = glam_release!(_visited_in_dense_5604, glam_args)
    end
    if __frontier_5579_in_dense_5620[]
        __frontier_5579_in_dense_5620 = glam_release!(__frontier_5579_in_dense_5620, glam_args)
    else
        __frontier_5579_in_dense_5620 = glam_release!(__frontier_5579_in_dense_5620, glam_args)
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
