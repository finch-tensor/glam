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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#8568 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8569 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8568, #init_arg#8569, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_15f65d6d96bd4d0fa48849088854c340(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#8570 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8571 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8570, #init_arg#8571, G, S, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_580522793a774e09a2d01760c1972bfa(v0,v1,v2,v3,v4)
        v3[] := finch_size(v0,0)
        v4[] := finch_size(v1,0)
        return v3,v4,v1,v0,v2
    end
end)

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8572 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8573 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8572, #init_arg#8573, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_c092b4269f8748c7a7237776d4ad99dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v17,v18)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #init_arg#8576 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8577 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#8565, #init_arg#8576, #init_arg#8577, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_8a0d2e1a6afb47479baddcf0d3307aa2(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := finch_size(v0,0)
        v8[] := finch_size(v0,1)
        return v1,v7,v8,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 4
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8584 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8585 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #init_arg#8584, #init_arg#8585, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_d51df9470dff4d9288b57b92dcb730cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := false
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v2,v8,v9,v10,v3,v4,v5,v6,v7,v0
    end
end)

# block kernel 5
# arguments: #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8592 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8593 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#8575, #frontier_in_dense#8578, #init_arg#8592, #init_arg#8593, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_9ab8f42b76e3499f96f393d3af8f1a1b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10[] := false
        v11[] := finch_size(v0,0)
        v12[] := finch_size(v0,1)
        return v1,v2,v11,v12,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 6
# arguments: ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ab7036f1226f478aa10d5474f03b5deb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v11,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 7
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v20 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_5c36a5a0204147d4b16afe2519f4a2b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16,v20,v27,v28)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] |= (v1[v30,v29] * v2[])
            end
        end
        for v31 = 1:v15
            for v32 = 1:v16
                if !isequal(v1[v32,v31],false)
                    v3[v32,v31] |= v1[v32,v31]
                end
            end
        end
        v11 .= false
        for v33 = 1:v15
            for v34 = 1:v16
                if !isequal(v1[v34,v33],false)
                    for v35 = 1:v20
                        if !isequal(Finch.and(Finch.and(v1[v34,v33],v4[v35,v34]),!(v3[Finch.follow(v35),v33])),false)
                            v11[v35,v33] |= Finch.and(Finch.and(v1[v34,v33],v4[v35,v34]),!(v3[Finch.follow(v35),v33]))
                        end
                    end
                end
            end
        end
        v1 .= false
        for v36 = 1:v27
            for v37 = 1:v28
                if !isequal(v11[v37,v36],false)
                    v1[v37,v36] <<Finch.initwrite(false)>>= v11[v37,v36]
                end
            end
        end
        v2[] += 1
        v12 .= false
        for v38 = 1:v27
            for v39 = 1:v28
                v12[] |= v11[v39,v38]
            end
        end
        return v5,v6,v11,v7,v8,v9,v10,v4,v1,v0,v2,v12,v3
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_0976d30f4ef94fdfad2c9de699626d39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= (v1[v29,v28] * v2[])
            end
        end
        return v3,v4,v5,v1,v6,v7,v8,v9,v10,v0,v2,v11
    end
end)

# block kernel 9
# arguments: #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#8587 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_use_dense#8587, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_7fa3f02f3ee343bf9c12c6f4cf6e4aa0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= v1[v29,v28]
            end
        end
        v11[] := true
        return v2,v3,v4,v1,v5,v0,v11,v6,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_ea6f05cb4f95443ba5ddd29129210fd4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13,v14)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v1[v28,v27],false)
                    v0[v28,v27] |= v1[v28,v27]
                end
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v0
    end
end)

# block kernel 11
# arguments: #visited_stored#8588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#8587 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_use_dense#8587, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e5ac4466f3cc48078a8d09833b5fed65(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v12,v8,v9,v10,v11,v1
    end
end)

# block kernel 12
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#8587 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_use_dense#8587, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_d4e7c7a5a3f240b3ae4e39d10b1d4785(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v1,v2,v3,v4,v5,v11,v6,v7,v8,v9,v10,v0
    end
end)

# block kernel 13
# arguments: #visited_use_dense#8587 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, #visited_use_dense#8587, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_91273632c0c043b99aadb8ddd2176834(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v12,v0,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_nnz#8597 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8565_use_dense#8595 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_to_sparse#8596 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_to_sparse#8596, ##frontier#8565_use_dense#8595, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_e8e9005ae7c640da8b9d5d1ad5e17419(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),!(v2[v32,v30]))
                    end
                end
            end
        end
        v11 .= 0
        for v33 = 1:v28
            for v34 = 1:v29
                v11[] += !isequal(v10[v34,v33],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 15
# arguments: ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8595 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8595, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_ca110a4fb5544b40b01d464c88ea8122(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],false)
                    v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
                end
            end
        end
        return v0,v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 16
# arguments: #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_b42af47e559241b9b72f30f4fc6be8cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[v29,v27])),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[v29,v27]))
                        end
                    end
                end
            end
        end
        return v3,v10,v0,v4,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 17
# arguments: ##frontier#8565_stored#8598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8595 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8595, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2afed82ac7014f51bc02f6d6ec6da13d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v12,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 18
# arguments: #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8595 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8595, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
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
    Finch.@finch_kernel function kernel_542c8cdc95e6478dbab009d1bc104e19(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 19
# arguments: ##frontier#8565_use_dense#8595 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9efe552f7ca54503934569976a08dd9b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 20
# arguments: #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_nnz#8601 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8565_use_dense#8599 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_to_sparse#8600 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_to_sparse#8600, ##frontier#8565_use_dense#8599, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_787eb6c9a6e14a1490e94e1bb9678e47(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),!(v2[Finch.follow(v32),v30]))
                    end
                end
            end
        end
        v11 .= 0
        for v33 = 1:v28
            for v34 = 1:v29
                v11[] += !isequal(v10[v34,v33],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 21
# arguments: ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8599 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8599, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_ca110a4fb5544b40b01d464c88ea8122

# block kernel 22
# arguments: #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_40b9241b8e7743628f7889186cf5204d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[Finch.follow(v29),v27])),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[Finch.follow(v29),v27]))
                        end
                    end
                end
            end
        end
        return v3,v10,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 23
# arguments: ##frontier#8565_stored#8602 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8599 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8599, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_2afed82ac7014f51bc02f6d6ec6da13d

# block kernel 24
# arguments: #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8599 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8599, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_542c8cdc95e6478dbab009d1bc104e19

# block kernel 25
# arguments: ##frontier#8565_use_dense#8599 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_9efe552f7ca54503934569976a08dd9b

# block kernel 26
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_43a2820029114bf9929041898983f4d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= (v1[v29,v28] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v0,v2,v11
    end
end)

# block kernel 27
# arguments: #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#8589 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_use_dense#8589, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_87e2f81bd1764fa2a2f5062737a9098d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= v1[v29,v28]
            end
        end
        v11[] := true
        return v2,v3,v4,v5,v6,v0,v11,v7,v1,v8,v9,v10
    end
end)

# block kernel 28
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_ac07df7ae9154119ba3390fd1d25885d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13,v14)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v1[v28,v27],false)
                    v0[v28,v27] |= v1[v28,v27]
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v0
    end
end)

# block kernel 29
# arguments: #visited_stored#8590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#8589 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_use_dense#8589, G, frontier, level, level_idx, visited
# reuses kernel_e5ac4466f3cc48078a8d09833b5fed65

# block kernel 30
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#8589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_use_dense#8589, G, frontier, level, level_idx, visited
# reuses kernel_d4e7c7a5a3f240b3ae4e39d10b1d4785

# block kernel 31
# arguments: #visited_use_dense#8589 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, #visited_use_dense#8589, G, frontier, level, level_idx, visited
# reuses kernel_91273632c0c043b99aadb8ddd2176834

# block kernel 32
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_nnz#8605 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8565_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_to_sparse#8604 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_to_sparse#8604, ##frontier#8565_use_dense#8603, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_35dafa946c4a47bd8634b49be4194896(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),!(v2[v32,v30]))
                    end
                end
            end
        end
        v11 .= 0
        for v33 = 1:v28
            for v34 = 1:v29
                v11[] += !isequal(v10[v34,v33],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 33
# arguments: ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8603, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_ca110a4fb5544b40b01d464c88ea8122

# block kernel 34
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_71480195d5ad4f009691fdfc7826af8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[v29,v27])),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[v29,v27]))
                        end
                    end
                end
            end
        end
        return v3,v10,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 35
# arguments: ##frontier#8565_stored#8606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8603, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_2afed82ac7014f51bc02f6d6ec6da13d

# block kernel 36
# arguments: #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8603, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_542c8cdc95e6478dbab009d1bc104e19

# block kernel 37
# arguments: ##frontier#8565_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_9efe552f7ca54503934569976a08dd9b

# block kernel 38
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_nnz#8609 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8565_use_dense#8607 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_to_sparse#8608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_to_sparse#8608, ##frontier#8565_use_dense#8607, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_2a674b8fd73349328a397085d2c21601(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),!(v2[Finch.follow(v32),v30]))
                    end
                end
            end
        end
        v11 .= 0
        for v33 = 1:v28
            for v34 = 1:v29
                v11[] += !isequal(v10[v34,v33],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 39
# arguments: ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8607 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8607, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_ca110a4fb5544b40b01d464c88ea8122

# block kernel 40
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_1060db072eca4014b7e00a696aae147c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[Finch.follow(v29),v27])),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[Finch.follow(v29),v27]))
                        end
                    end
                end
            end
        end
        return v3,v10,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 41
# arguments: ##frontier#8565_stored#8610 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8607 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8607, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_2afed82ac7014f51bc02f6d6ec6da13d

# block kernel 42
# arguments: #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8607 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8607, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_542c8cdc95e6478dbab009d1bc104e19

# block kernel 43
# arguments: ##frontier#8565_use_dense#8607 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_9efe552f7ca54503934569976a08dd9b

# block kernel 44
# arguments: ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#8581 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#8579 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8580 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_to_sparse#8580, #frontier_use_dense#8579, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_93facc1e78454d75b380f111c2ff7705(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                v10[v31,v30] <<Finch.initwrite(false)>>= v0[v31,v30]
            end
        end
        v11 .= 0
        for v32 = 1:v14
            for v33 = 1:v15
                v11[] += !isequal(v0[v33,v32],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v1,v2,v10,v13,v12,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 45
# arguments: ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8579 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_use_dense#8579, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_3bf7e6b268044c03abbaa02e742841c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],false)
                    v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 46
# arguments: ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_7ca06be1baa64865bab39db03c742a73(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 47
# arguments: #frontier_stored#8582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_use_dense#8579, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_0f2ea1f1a07046f1943bf2a26efee5e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v12,v6,v7,v8,v1,v9,v10,v11
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8579 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_use_dense#8579, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_8b68bdab715a4828b1cd28ec539eddd8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v1,v2,v3,v11,v4,v5,v6,v7,v0,v8,v9,v10
    end
end)

# block kernel 49
# arguments: #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#8581 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#8579 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8580 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_to_sparse#8580, #frontier_use_dense#8579, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_dd6c1475768f4f79b8962e05b9fa7dd0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                v10[v31,v30] <<Finch.initwrite(false)>>= v0[v31,v30]
            end
        end
        v11 .= 0
        for v32 = 1:v28
            for v33 = 1:v29
                v11[] += !isequal(v10[v33,v32],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v1,v2,v0,v10,v13,v12,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 50
# arguments: #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8579 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_use_dense#8579, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_4c61c3ea77f44ec9a7bc4475c6de21e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],false)
                    v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 51
# arguments: #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_9cf57d04643442ff9ddddc814b6cb744(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 52
# arguments: #frontier_stored#8582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_use_dense#8579, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_0f2ea1f1a07046f1943bf2a26efee5e4

# block kernel 53
# arguments: #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_use_dense#8579 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_use_dense#8579, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_ef01fdf9059a421dac63dbc66f3c4534(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #frontier_use_dense#8579 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #frontier_use_dense#8579, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_365ce31c73b0444d92177373d3373176(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v12,v0,v6,v7,v8,v9,v10,v1,v11
    end
end)

# block kernel 55
# arguments: #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_edf7c4c3a69e44edbad104b0abe7acf4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                v12[] |= v0[v30,v29]
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v12,v11
    end
end)

# block kernel 56
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_36eecf8e01104189a4394c9a02f4362d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))

function multi_source_bfs(G, S)
    local _init_arg_8568, _init_arg_8569, level, _init_arg_8570, _init_arg_8571, visited, frontier, level_idx, nonempty, _init_arg_8572, _init_arg_8573, _frontier_8565, _init_arg_8576, _init_arg_8577, _frontier_alt_8575, _frontier_in_dense_8578, _init_arg_8584, _init_arg_8585, _visited_alt_8583, _visited_in_dense_8586, _init_arg_8592, _init_arg_8593, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _visited_use_dense_8587, _visited_stored_8588, __frontier_8565_nnz_8597, __frontier_8565_use_dense_8595, __frontier_8565_to_sparse_8596, __frontier_8565_stored_8598, __frontier_8565_nnz_8601, __frontier_8565_use_dense_8599, __frontier_8565_to_sparse_8600, __frontier_8565_stored_8602, _visited_use_dense_8589, _visited_stored_8590, __frontier_8565_nnz_8605, __frontier_8565_use_dense_8603, __frontier_8565_to_sparse_8604, __frontier_8565_stored_8606, __frontier_8565_nnz_8609, __frontier_8565_use_dense_8607, __frontier_8565_to_sparse_8608, __frontier_8565_stored_8610, _frontier_nnz_8581, _frontier_use_dense_8579, _frontier_to_sparse_8580, _frontier_stored_8582
    glam_args = (G, S, )
    _init_arg_8568 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8569 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8568, _init_arg_8569, G, S, ) = kernel_15f65d6d96bd4d0fa48849088854c340(S, G, _init_arg_8568, _init_arg_8569)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_8568[]) * Int(_init_arg_8569[]))), Int(_init_arg_8569[])), Int(_init_arg_8568[])))
    _init_arg_8568 = glam_release!(_init_arg_8568, glam_args)
    _init_arg_8569 = glam_release!(_init_arg_8569, glam_args)
    _init_arg_8570 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8571 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8570, _init_arg_8571, G, S, level, ) = kernel_580522793a774e09a2d01760c1972bfa(S, G, level, _init_arg_8570, _init_arg_8571)
    visited = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8570[]) * Int(_init_arg_8571[]))), Int(_init_arg_8571[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8570[]) + 1)), zeros(Bool, Int(_init_arg_8570[]) * Int(_init_arg_8571[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8570[])))
    _init_arg_8570 = glam_release!(_init_arg_8570, glam_args)
    _init_arg_8571 = glam_release!(_init_arg_8571, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8572 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8573 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8572, _init_arg_8573, G, frontier, level, level_idx, nonempty, visited, ) = kernel_c092b4269f8748c7a7237776d4ad99dc(S, G, level, visited, frontier, level_idx, nonempty, _init_arg_8572, _init_arg_8573, finch_size(S, 0), finch_size(S, 1), finch_size(frontier, 0), finch_size(frontier, 1))
    _frontier_8565 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8572[]) * Int(_init_arg_8573[]))), Int(_init_arg_8573[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8572[]) + 1)), zeros(Bool, Int(_init_arg_8572[]) * Int(_init_arg_8573[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8572[])))
    _init_arg_8572 = glam_release!(_init_arg_8572, glam_args)
    _init_arg_8573 = glam_release!(_init_arg_8573, glam_args)
    _init_arg_8576 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8577 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_8565, _init_arg_8576, _init_arg_8577, G, frontier, level, level_idx, nonempty, visited, ) = kernel_8a0d2e1a6afb47479baddcf0d3307aa2(frontier, _frontier_8565, G, level, level_idx, nonempty, visited, _init_arg_8576, _init_arg_8577)
    _frontier_alt_8575 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8576[]) * Int(_init_arg_8577[]))), Int(_init_arg_8577[])), Int(_init_arg_8576[])))
    _init_arg_8576 = glam_release!(_init_arg_8576, glam_args)
    _init_arg_8577 = glam_release!(_init_arg_8577, glam_args)
    _frontier_in_dense_8578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8584 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8585 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _init_arg_8584, _init_arg_8585, G, frontier, level, level_idx, nonempty, visited, ) = kernel_d51df9470dff4d9288b57b92dcb730cc(visited, _frontier_8565, _frontier_alt_8575, G, frontier, level, level_idx, nonempty, _frontier_in_dense_8578, _init_arg_8584, _init_arg_8585)
    _visited_alt_8583 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8584[]) * Int(_init_arg_8585[]))), Int(_init_arg_8585[])), Int(_init_arg_8584[])))
    _init_arg_8584 = glam_release!(_init_arg_8584, glam_args)
    _init_arg_8585 = glam_release!(_init_arg_8585, glam_args)
    _visited_in_dense_8586 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8592 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8593 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_8575, _frontier_in_dense_8578, _init_arg_8592, _init_arg_8593, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, ) = kernel_9ab8f42b76e3499f96f393d3af8f1a1b(_frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_8586, _init_arg_8592, _init_arg_8593)
    _frontier_8565 = glam_release!(_frontier_8565, glam_args)
    __frontier_8565_alt_8591 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8592[]) * Int(_init_arg_8593[]))), Int(_init_arg_8593[])), Int(_init_arg_8592[])))
    _init_arg_8592 = glam_release!(_init_arg_8592, glam_args)
    _init_arg_8593 = glam_release!(_init_arg_8593, glam_args)
    __frontier_8565_in_dense_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, ) = kernel_ab7036f1226f478aa10d5474f03b5deb(__frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, __frontier_8565_in_dense_8594)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
        nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, ) = kernel_5c36a5a0204147d4b16afe2519f4a2b5(level, frontier, level_idx, visited, G, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, _frontier_8565, nonempty, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_8578[]
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_0976d30f4ef94fdfad2c9de699626d39(level, _frontier_alt_8575, level_idx, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, visited, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
                if _visited_in_dense_8586[]
                    _visited_in_dense_8586 = glam_release!(_visited_in_dense_8586, glam_args)
                    _visited_use_dense_8587 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8587, G, frontier, level, level_idx, visited, ) = kernel_7fa3f02f3ee343bf9c12c6f4cf6e4aa0(_visited_alt_8583, _frontier_alt_8575, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_in_dense_8578, G, frontier, level, level_idx, visited, _visited_use_dense_8587, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
                else
                    _visited_in_dense_8586 = glam_release!(_visited_in_dense_8586, glam_args)
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, visited, ) = kernel_ea6f05cb4f95443ba5ddd29129210fd4(visited, _frontier_alt_8575, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
                    _visited_stored_8588 = glam_dimension_size(visited, 1)
                    _visited_use_dense_8587 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8587, G, frontier, level, level_idx, visited, ) = kernel_e5ac4466f3cc48078a8d09833b5fed65(_visited_stored_8588, visited, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, _visited_use_dense_8587)
                    _visited_stored_8588 = glam_release!(_visited_stored_8588, glam_args)
                    if _visited_use_dense_8587[]
                        _visited_alt_8583 = glam_release!(_visited_alt_8583, glam_args)
                        _visited_alt_8583 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8587, G, frontier, level, level_idx, visited, ) = kernel_d4e7c7a5a3f240b3ae4e39d10b1d4785(visited, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_use_dense_8587, G, frontier, level, level_idx, _visited_alt_8583, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
                _visited_in_dense_8586 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, _visited_use_dense_8587, G, frontier, level, level_idx, visited, ) = kernel_91273632c0c043b99aadb8ddd2176834(_visited_use_dense_8587, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, visited, _visited_in_dense_8586)
                if _visited_use_dense_8587[]
                    _visited_use_dense_8587 = glam_release!(_visited_use_dense_8587, glam_args)
                    if __frontier_8565_in_dense_8594[]
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                        __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8575, 0), finch_size(G, 1), ))
                        __frontier_8565_nnz_8597 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8565_use_dense_8595 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8565_to_sparse_8596 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_to_sparse_8596, __frontier_8565_use_dense_8595, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_e8e9005ae7c640da8b9d5d1ad5e17419(_frontier_alt_8575, G, _visited_alt_8583, _frontier_8565, _frontier_in_dense_8578, _visited_in_dense_8586, frontier, level, level_idx, visited, __frontier_8565_alt_8591, __frontier_8565_nnz_8597, __frontier_8565_use_dense_8595, __frontier_8565_to_sparse_8596, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1), finch_size(G, 1), finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        __frontier_8565_nnz_8597 = glam_release!(__frontier_8565_nnz_8597, glam_args)
                        if __frontier_8565_to_sparse_8596[]
                            __frontier_8565_to_sparse_8596 = glam_release!(__frontier_8565_to_sparse_8596, glam_args)
                            _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                            _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8595, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ca110a4fb5544b40b01d464c88ea8122(__frontier_8565_alt_8591, __frontier_8565_use_dense_8595, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_8565, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        else
                            __frontier_8565_to_sparse_8596 = glam_release!(__frontier_8565_to_sparse_8596, glam_args)
                        end
                    else
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                        _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8575, 0), finch_size(G, 1), ))
                        (__frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_b42af47e559241b9b72f30f4fc6be8cf(_frontier_alt_8575, G, _visited_alt_8583, __frontier_8565_alt_8591, _frontier_in_dense_8578, _visited_in_dense_8586, frontier, level, level_idx, visited, _frontier_8565, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1), finch_size(G, 1))
                        __frontier_8565_stored_8598 = glam_dimension_size(_frontier_8565, 1)
                        __frontier_8565_use_dense_8595 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_use_dense_8595, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_2afed82ac7014f51bc02f6d6ec6da13d(__frontier_8565_stored_8598, _frontier_8565, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_use_dense_8595)
                        __frontier_8565_stored_8598 = glam_release!(__frontier_8565_stored_8598, glam_args)
                        if __frontier_8565_use_dense_8595[]
                            __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                            __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8595, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_542c8cdc95e6478dbab009d1bc104e19(_frontier_8565, __frontier_8565_use_dense_8595, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_alt_8591, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                        end
                    end
                    __frontier_8565_in_dense_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_9efe552f7ca54503934569976a08dd9b(__frontier_8565_use_dense_8595, __frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_in_dense_8594)
                    __frontier_8565_use_dense_8595 = glam_release!(__frontier_8565_use_dense_8595, glam_args)
                else
                    _visited_use_dense_8587 = glam_release!(_visited_use_dense_8587, glam_args)
                    if __frontier_8565_in_dense_8594[]
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                        __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8575, 0), finch_size(G, 1), ))
                        __frontier_8565_nnz_8601 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8565_use_dense_8599 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8565_to_sparse_8600 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_to_sparse_8600, __frontier_8565_use_dense_8599, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_787eb6c9a6e14a1490e94e1bb9678e47(_frontier_alt_8575, G, visited, _frontier_8565, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, frontier, level, level_idx, __frontier_8565_alt_8591, __frontier_8565_nnz_8601, __frontier_8565_use_dense_8599, __frontier_8565_to_sparse_8600, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1), finch_size(G, 1), finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        __frontier_8565_nnz_8601 = glam_release!(__frontier_8565_nnz_8601, glam_args)
                        if __frontier_8565_to_sparse_8600[]
                            __frontier_8565_to_sparse_8600 = glam_release!(__frontier_8565_to_sparse_8600, glam_args)
                            _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                            _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8599, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ca110a4fb5544b40b01d464c88ea8122(__frontier_8565_alt_8591, __frontier_8565_use_dense_8599, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_8565, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        else
                            __frontier_8565_to_sparse_8600 = glam_release!(__frontier_8565_to_sparse_8600, glam_args)
                        end
                    else
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                        _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8575, 0), finch_size(G, 1), ))
                        (__frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_40b9241b8e7743628f7889186cf5204d(_frontier_alt_8575, G, visited, __frontier_8565_alt_8591, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, frontier, level, level_idx, _frontier_8565, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1), finch_size(G, 1))
                        __frontier_8565_stored_8602 = glam_dimension_size(_frontier_8565, 1)
                        __frontier_8565_use_dense_8599 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_use_dense_8599, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_2afed82ac7014f51bc02f6d6ec6da13d(__frontier_8565_stored_8602, _frontier_8565, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_use_dense_8599)
                        __frontier_8565_stored_8602 = glam_release!(__frontier_8565_stored_8602, glam_args)
                        if __frontier_8565_use_dense_8599[]
                            __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                            __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8599, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_542c8cdc95e6478dbab009d1bc104e19(_frontier_8565, __frontier_8565_use_dense_8599, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_alt_8591, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                        end
                    end
                    __frontier_8565_in_dense_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_9efe552f7ca54503934569976a08dd9b(__frontier_8565_use_dense_8599, __frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_in_dense_8594)
                    __frontier_8565_use_dense_8599 = glam_release!(__frontier_8565_use_dense_8599, glam_args)
                end
            else
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_43a2820029114bf9929041898983f4d4(level, frontier, level_idx, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, visited, finch_size(frontier, 0), finch_size(frontier, 1))
                if _visited_in_dense_8586[]
                    _visited_in_dense_8586 = glam_release!(_visited_in_dense_8586, glam_args)
                    _visited_use_dense_8589 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8589, G, frontier, level, level_idx, visited, ) = kernel_87e2f81bd1764fa2a2f5062737a9098d(_visited_alt_8583, frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, G, level, level_idx, visited, _visited_use_dense_8589, finch_size(frontier, 0), finch_size(frontier, 1))
                else
                    _visited_in_dense_8586 = glam_release!(_visited_in_dense_8586, glam_args)
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, visited, ) = kernel_ac07df7ae9154119ba3390fd1d25885d(visited, frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, level, level_idx, finch_size(frontier, 0), finch_size(frontier, 1))
                    _visited_stored_8590 = glam_dimension_size(visited, 1)
                    _visited_use_dense_8589 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8589, G, frontier, level, level_idx, visited, ) = kernel_e5ac4466f3cc48078a8d09833b5fed65(_visited_stored_8590, visited, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, _visited_use_dense_8589)
                    _visited_stored_8590 = glam_release!(_visited_stored_8590, glam_args)
                    if _visited_use_dense_8589[]
                        _visited_alt_8583 = glam_release!(_visited_alt_8583, glam_args)
                        _visited_alt_8583 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8589, G, frontier, level, level_idx, visited, ) = kernel_d4e7c7a5a3f240b3ae4e39d10b1d4785(visited, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_use_dense_8589, G, frontier, level, level_idx, _visited_alt_8583, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
                _visited_in_dense_8586 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, _visited_use_dense_8589, G, frontier, level, level_idx, visited, ) = kernel_91273632c0c043b99aadb8ddd2176834(_visited_use_dense_8589, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, visited, _visited_in_dense_8586)
                if _visited_use_dense_8589[]
                    _visited_use_dense_8589 = glam_release!(_visited_use_dense_8589, glam_args)
                    if __frontier_8565_in_dense_8594[]
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                        __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                        __frontier_8565_nnz_8605 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8565_use_dense_8603 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8565_to_sparse_8604 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_to_sparse_8604, __frontier_8565_use_dense_8603, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_35dafa946c4a47bd8634b49be4194896(frontier, G, _visited_alt_8583, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_in_dense_8586, level, level_idx, visited, __frontier_8565_alt_8591, __frontier_8565_nnz_8605, __frontier_8565_use_dense_8603, __frontier_8565_to_sparse_8604, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        __frontier_8565_nnz_8605 = glam_release!(__frontier_8565_nnz_8605, glam_args)
                        if __frontier_8565_to_sparse_8604[]
                            __frontier_8565_to_sparse_8604 = glam_release!(__frontier_8565_to_sparse_8604, glam_args)
                            _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                            _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8603, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ca110a4fb5544b40b01d464c88ea8122(__frontier_8565_alt_8591, __frontier_8565_use_dense_8603, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_8565, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        else
                            __frontier_8565_to_sparse_8604 = glam_release!(__frontier_8565_to_sparse_8604, glam_args)
                        end
                    else
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                        _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_71480195d5ad4f009691fdfc7826af8a(frontier, G, _visited_alt_8583, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_in_dense_8586, level, level_idx, visited, _frontier_8565, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_8565_stored_8606 = glam_dimension_size(_frontier_8565, 1)
                        __frontier_8565_use_dense_8603 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_use_dense_8603, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_2afed82ac7014f51bc02f6d6ec6da13d(__frontier_8565_stored_8606, _frontier_8565, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_use_dense_8603)
                        __frontier_8565_stored_8606 = glam_release!(__frontier_8565_stored_8606, glam_args)
                        if __frontier_8565_use_dense_8603[]
                            __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                            __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8603, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_542c8cdc95e6478dbab009d1bc104e19(_frontier_8565, __frontier_8565_use_dense_8603, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_alt_8591, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                        end
                    end
                    __frontier_8565_in_dense_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_9efe552f7ca54503934569976a08dd9b(__frontier_8565_use_dense_8603, __frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_in_dense_8594)
                    __frontier_8565_use_dense_8603 = glam_release!(__frontier_8565_use_dense_8603, glam_args)
                else
                    _visited_use_dense_8589 = glam_release!(_visited_use_dense_8589, glam_args)
                    if __frontier_8565_in_dense_8594[]
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                        __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                        __frontier_8565_nnz_8609 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8565_use_dense_8607 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8565_to_sparse_8608 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_to_sparse_8608, __frontier_8565_use_dense_8607, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_2a674b8fd73349328a397085d2c21601(frontier, G, visited, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, level, level_idx, __frontier_8565_alt_8591, __frontier_8565_nnz_8609, __frontier_8565_use_dense_8607, __frontier_8565_to_sparse_8608, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        __frontier_8565_nnz_8609 = glam_release!(__frontier_8565_nnz_8609, glam_args)
                        if __frontier_8565_to_sparse_8608[]
                            __frontier_8565_to_sparse_8608 = glam_release!(__frontier_8565_to_sparse_8608, glam_args)
                            _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                            _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8607, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ca110a4fb5544b40b01d464c88ea8122(__frontier_8565_alt_8591, __frontier_8565_use_dense_8607, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_8565, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        else
                            __frontier_8565_to_sparse_8608 = glam_release!(__frontier_8565_to_sparse_8608, glam_args)
                        end
                    else
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                        _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_1060db072eca4014b7e00a696aae147c(frontier, G, visited, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, level, level_idx, _frontier_8565, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_8565_stored_8610 = glam_dimension_size(_frontier_8565, 1)
                        __frontier_8565_use_dense_8607 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_use_dense_8607, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_2afed82ac7014f51bc02f6d6ec6da13d(__frontier_8565_stored_8610, _frontier_8565, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_use_dense_8607)
                        __frontier_8565_stored_8610 = glam_release!(__frontier_8565_stored_8610, glam_args)
                        if __frontier_8565_use_dense_8607[]
                            __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                            __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8607, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_542c8cdc95e6478dbab009d1bc104e19(_frontier_8565, __frontier_8565_use_dense_8607, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_alt_8591, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                        end
                    end
                    __frontier_8565_in_dense_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_9efe552f7ca54503934569976a08dd9b(__frontier_8565_use_dense_8607, __frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_in_dense_8594)
                    __frontier_8565_use_dense_8607 = glam_release!(__frontier_8565_use_dense_8607, glam_args)
                end
            end
            if __frontier_8565_in_dense_8594[]
                if _frontier_in_dense_8578[]
                    _frontier_in_dense_8578 = glam_release!(_frontier_in_dense_8578, glam_args)
                    _frontier_alt_8575 = glam_release!(_frontier_alt_8575, glam_args)
                    _frontier_alt_8575 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                    _frontier_nnz_8581 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_8579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_8580 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_to_sparse_8580, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_93facc1e78454d75b380f111c2ff7705(__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_alt_8575, _frontier_nnz_8581, _frontier_use_dense_8579, _frontier_to_sparse_8580, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                    _frontier_nnz_8581 = glam_release!(_frontier_nnz_8581, glam_args)
                    if _frontier_to_sparse_8580[]
                        _frontier_to_sparse_8580 = glam_release!(_frontier_to_sparse_8580, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_3bf7e6b268044c03abbaa02e742841c9(__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, frontier, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                    else
                        _frontier_to_sparse_8580 = glam_release!(_frontier_to_sparse_8580, glam_args)
                    end
                else
                    _frontier_in_dense_8578 = glam_release!(_frontier_in_dense_8578, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_7ca06be1baa64865bab39db03c742a73(__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, frontier, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                    _frontier_stored_8582 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_8579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_0f2ea1f1a07046f1943bf2a26efee5e4(_frontier_stored_8582, frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, _frontier_use_dense_8579)
                    _frontier_stored_8582 = glam_release!(_frontier_stored_8582, glam_args)
                    if _frontier_use_dense_8579[]
                        _frontier_alt_8575 = glam_release!(_frontier_alt_8575, glam_args)
                        _frontier_alt_8575 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(frontier, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_8b68bdab715a4828b1cd28ec539eddd8(frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, _frontier_alt_8575, finch_size(frontier, 0), finch_size(frontier, 1))
                    end
                end
            else
                if _frontier_in_dense_8578[]
                    _frontier_in_dense_8578 = glam_release!(_frontier_in_dense_8578, glam_args)
                    _frontier_alt_8575 = glam_release!(_frontier_alt_8575, glam_args)
                    _frontier_alt_8575 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                    _frontier_nnz_8581 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_8579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_8580 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_to_sparse_8580, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_dd6c1475768f4f79b8962e05b9fa7dd0(_frontier_8565, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_alt_8575, _frontier_nnz_8581, _frontier_use_dense_8579, _frontier_to_sparse_8580, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
                    _frontier_nnz_8581 = glam_release!(_frontier_nnz_8581, glam_args)
                    if _frontier_to_sparse_8580[]
                        _frontier_to_sparse_8580 = glam_release!(_frontier_to_sparse_8580, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_4c61c3ea77f44ec9a7bc4475c6de21e7(_frontier_alt_8575, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, frontier, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
                    else
                        _frontier_to_sparse_8580 = glam_release!(_frontier_to_sparse_8580, glam_args)
                    end
                else
                    _frontier_in_dense_8578 = glam_release!(_frontier_in_dense_8578, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_9cf57d04643442ff9ddddc814b6cb744(_frontier_8565, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, frontier, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                    _frontier_stored_8582 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_8579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_0f2ea1f1a07046f1943bf2a26efee5e4(_frontier_stored_8582, frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, _frontier_use_dense_8579)
                    _frontier_stored_8582 = glam_release!(_frontier_stored_8582, glam_args)
                    if _frontier_use_dense_8579[]
                        _frontier_alt_8575 = glam_release!(_frontier_alt_8575, glam_args)
                        _frontier_alt_8575 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ef01fdf9059a421dac63dbc66f3c4534(_frontier_8565, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_alt_8575, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                    end
                end
            end
            _frontier_in_dense_8578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_365ce31c73b0444d92177373d3373176(_frontier_use_dense_8579, level_idx, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, visited, _frontier_in_dense_8578)
            if _frontier_use_dense_8579[]
                _frontier_use_dense_8579 = glam_release!(_frontier_use_dense_8579, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, ) = kernel_edf7c4c3a69e44edbad104b0abe7acf4(_frontier_alt_8575, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
            else
                _frontier_use_dense_8579 = glam_release!(_frontier_use_dense_8579, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, ) = kernel_36eecf8e01104189a4394c9a02f4362d(frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
    _frontier_8565 = glam_release!(_frontier_8565, glam_args)
    _frontier_alt_8575 = glam_release!(_frontier_alt_8575, glam_args)
    _visited_alt_8583 = glam_release!(_visited_alt_8583, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    visited = glam_release!(visited, glam_args)
    if _frontier_in_dense_8578[]
        _frontier_in_dense_8578 = glam_release!(_frontier_in_dense_8578, glam_args)
    else
        _frontier_in_dense_8578 = glam_release!(_frontier_in_dense_8578, glam_args)
    end
    if _visited_in_dense_8586[]
        _visited_in_dense_8586 = glam_release!(_visited_in_dense_8586, glam_args)
    else
        _visited_in_dense_8586 = glam_release!(_visited_in_dense_8586, glam_args)
    end
    if __frontier_8565_in_dense_8594[]
        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
    else
        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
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
