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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#8582 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8583 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8582, #init_arg#8583, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f49cd9b1d3db4307bcc1bf2ed0b318c1(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#8584 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8585 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8584, #init_arg#8585, G, S, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_b7670b9b12d24a7fba90764715ee4d52(v0,v1,v2,v3,v4)
        v3[] := finch_size(v0,0)
        v4[] := finch_size(v1,0)
        return v3,v4,v1,v0,v2
    end
end)

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8586 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8587 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8586, #init_arg#8587, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_e1ed0d5de3a3488a895799725db77ac0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v17,v18)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #init_arg#8590 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8591 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#8579, #init_arg#8590, #init_arg#8591, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_8e24676891e84dd8ac1647e09f6a7c7e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := finch_size(v0,0)
        v8[] := finch_size(v0,1)
        return v1,v7,v8,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 4
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8598 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8599 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #init_arg#8598, #init_arg#8599, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_c7b48660596a462db241d63cee460887(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := false
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v2,v8,v9,v10,v3,v4,v5,v6,v7,v0
    end
end)

# block kernel 5
# arguments: #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8606 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8607 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#8589, #frontier_in_dense#8592, #init_arg#8606, #init_arg#8607, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_241a0ed53fd347beb94922fec4c54a30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10[] := false
        v11[] := finch_size(v0,0)
        v12[] := finch_size(v0,1)
        return v1,v2,v11,v12,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 6
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_ed20e1f819424fee928de512647704f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v11,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 7
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_5822063fb8b1431280c4c7bebef71679(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16,v20,v27,v28)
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
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_68e90042b7a843b08d750d02a4c83155(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v24,v25)
        for v40 = 1:v24
            for v41 = 1:v25
                v0[v41,v40] |= (v1[v41,v40] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v20,v0,v2,v21
    end
end)

# block kernel 9
# arguments: #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#8601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_use_dense#8601, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_39386d6b8efe4252a36a517177007714(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v24,v25)
        for v40 = 1:v24
            for v41 = 1:v25
                v0[v41,v40] |= v1[v41,v40]
            end
        end
        v21[] := true
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v0,v21,v16,v17,v18,v19,v20
    end
end)

# block kernel 10
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_63591a79dcc5483e94461d1b60a7061e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v23,v24)
        for v39 = 1:v23
            for v40 = 1:v24
                if !isequal(v1[v40,v39],false)
                    v0[v40,v39] |= v1[v40,v39]
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v0
    end
end)

# block kernel 11
# arguments: #visited_stored#8602 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#8601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_use_dense#8601, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b8eb4ec4ab254c5383afe7395fb81300(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v22,v18,v19,v20,v21,v1
    end
end)

# block kernel 12
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#8601 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_use_dense#8601, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_ec0f4f4ada344fb29abed15212cd50ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v16,v17,v18,v19,v20,v0
    end
end)

# block kernel 13
# arguments: #visited_use_dense#8601 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, #visited_use_dense#8601, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ad40439c44e64ee2b59b3b67bd098241(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22,v0,v17,v18,v19,v20,v21
    end
end)

# block kernel 14
# arguments: #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#8652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8654 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #push_pull_condition#8654, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_128a8c23721f4289b14ae066da3b8869(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(finch_size(v1,1),v3[]),1))
        v21[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v1,1),finch_size(v4,0)),1)) * max(min(finch_size(v0,1),v5[]),1))
        v22[] := (v20[] <= v21[])
        return v3,v6,v7,v8,v9,v10,v11,v12,v2,v5,v13,v1,v14,v22,v0,v15,v4,v16,v17,v18,v19
    end
end)

# block kernel 15
# arguments: #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#9592 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_1b4acab273ca42dc8714d7a9eb4bd3f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[v42,v40],v1[v42,v41]),!(v2[v41,v40]))
                    end
                    v20[v41,v40] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v0,v13,v2,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 16
# arguments: #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_b1a58f4f9c5b49ae9aa6602a1c85bd3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[v41,v39]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v0,v14,v2,v15,v1,v16,v17,v18,v19
    end
end)

# block kernel 17
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_nnz#8611 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8579_use_dense#8609 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8579_to_sparse#8610 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_to_sparse#8610, ##frontier#8579_use_dense#8609, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_749d6a3f4e424765804da3db6fc61f3e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= 0
        for v42 = 1:v24
            for v43 = 1:v25
                v21[] += !isequal(v0[v43,v42],false)
            end
        end
        v22[] := (v21[] > (0.1 * (finch_size(v0,0) * finch_size(v0,1))))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v23,v22,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 18
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_use_dense#8609 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8609, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_5f525bff9e334f279489fa82d1dd9af6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                if !isequal(v0[v41,v40],false)
                    v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v21,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 19
# arguments: #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#8658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier_alt#8589, #frontier_in_dense#8592, #push_pull_condition#8660, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f74d762e9289455381e6a0cd86707f63(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(finch_size(v1,1),v3[]),1))
        v21[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v1,1),finch_size(v4,0)),1)) * max(min(finch_size(v0,1),v5[]),1))
        v22[] := (v20[] <= v21[])
        return v6,v3,v7,v8,v9,v10,v11,v12,v13,v2,v5,v1,v14,v22,v0,v15,v4,v16,v17,v18,v19
    end
end)

# block kernel 20
# arguments: #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#9853 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_1f93e9f1f87743729efd2b56d9e8d3e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[v42,v40],v1[v42,v41]),!(v2[v41,v40]))
                    end
                    if !isequal(v21[],false)
                        v20[v41,v40] |= v21[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v0,v13,v2,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 21
# arguments: #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_e6c9eae85d8a43b4a900b6023c4ee385(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        if !isequal(Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[v41,v39])),false)
                            v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[v41,v39]))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v0,v14,v2,v15,v1,v16,v17,v18,v19
    end
end)

# block kernel 22
# arguments: ##frontier#8579_stored#8612 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_use_dense#8609 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8609, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2f5d056124114d23a3ec9dcf9af436c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v22,v11,v12,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 23
# arguments: #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_use_dense#8609 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8609, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_3f533c8b18ea4213b744e136fec72ad2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 24
# arguments: ##frontier#8579_use_dense#8609 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b16d467d7f3448d18f70c25dbf4a41e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v22,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 25
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_stored#8701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#8664 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8666 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #push_pull_condition#8666, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_55302a45f885493784301e1412b65d38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min((finch_size(v0,1) - v2[]),finch_size(v3,0)),1)) * max(min(finch_size(v1,1),v4[]),1))
        v22[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v1,1),finch_size(v5,0)),1)) * max(min((finch_size(v0,1) - v2[]),v6[]),1))
        v23[] := (v21[] <= v22[])
        return v7,v8,v4,v9,v10,v11,v12,v13,v3,v6,v14,v1,v15,v23,v16,v17,v5,v18,v19,v20,v0
    end
end)

# block kernel 26
# arguments: #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10238 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_4c58e88a108546ceb42c4f7012625cbe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[v42,v40],v1[v42,v41]),!(v2[v41,v40]))
                    end
                    v20[v41,v40] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v2
    end
end)

# block kernel 27
# arguments: #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_65a2ba921bc04cd48a7c0eb26520a716(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[Finch.follow(v41),v39]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v0,v14,v15,v16,v1,v17,v18,v19,v2
    end
end)

# block kernel 28
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_nnz#8615 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8579_use_dense#8613 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8579_to_sparse#8614 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_to_sparse#8614, ##frontier#8579_use_dense#8613, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_749d6a3f4e424765804da3db6fc61f3e

# block kernel 29
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_use_dense#8613 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8613, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_5f525bff9e334f279489fa82d1dd9af6

# block kernel 30
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_stored#8702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#8670 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8672 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier_alt#8589, #frontier_in_dense#8592, #push_pull_condition#8672, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a4595cb35c3946a8bd53ff2e516173dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min((finch_size(v0,1) - v2[]),finch_size(v3,0)),1)) * max(min(finch_size(v1,1),v4[]),1))
        v22[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v1,1),finch_size(v5,0)),1)) * max(min((finch_size(v0,1) - v2[]),v6[]),1))
        v23[] := (v21[] <= v22[])
        return v7,v8,v9,v4,v10,v11,v12,v13,v14,v3,v6,v1,v15,v23,v16,v17,v5,v18,v19,v20,v0
    end
end)

# block kernel 31
# arguments: #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10563 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_23ceaeda1f1846838ffbd01db12975e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[v42,v40],v1[v42,v41]),!(v2[v41,v40]))
                    end
                    if !isequal(v21[],false)
                        v20[v41,v40] |= v21[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v0,v13,v14,v15,v16,v17,v18,v19,v2
    end
end)

# block kernel 32
# arguments: #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_fda15f40342a474da1c85e9529a33876(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        if !isequal(Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[Finch.follow(v41),v39])),false)
                            v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[Finch.follow(v41),v39]))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v0,v14,v15,v16,v1,v17,v18,v19,v2
    end
end)

# block kernel 33
# arguments: ##frontier#8579_stored#8616 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_use_dense#8613 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8613, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_2f5d056124114d23a3ec9dcf9af436c4

# block kernel 34
# arguments: #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_use_dense#8613 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8613, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_3f533c8b18ea4213b744e136fec72ad2

# block kernel 35
# arguments: ##frontier#8579_use_dense#8613 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_b16d467d7f3448d18f70c25dbf4a41e7

# block kernel 36
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_5e6abd7cccc94387a950aeea116e6700(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v24,v25)
        for v40 = 1:v24
            for v41 = 1:v25
                v0[v41,v40] |= (v1[v41,v40] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v1,v0,v2,v21
    end
end)

# block kernel 37
# arguments: #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_use_dense#8603, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_dad0fef1f80a4e66860c0038a8742e3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v24,v25)
        for v40 = 1:v24
            for v41 = 1:v25
                v0[v41,v40] |= v1[v41,v40]
            end
        end
        v21[] := true
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v21,v17,v1,v18,v19,v20
    end
end)

# block kernel 38
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_d3159c7bdfbf49ee8688ed5e298850d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v23,v24)
        for v39 = 1:v23
            for v40 = 1:v24
                if !isequal(v1[v40,v39],false)
                    v0[v40,v39] |= v1[v40,v39]
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v1,v19,v20,v0
    end
end)

# block kernel 39
# arguments: #visited_stored#8604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_use_dense#8603, G, frontier, level, level_idx, visited
# reuses kernel_b8eb4ec4ab254c5383afe7395fb81300

# block kernel 40
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_use_dense#8603, G, frontier, level, level_idx, visited
# reuses kernel_ec0f4f4ada344fb29abed15212cd50ca

# block kernel 41
# arguments: #visited_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, #visited_use_dense#8603, G, frontier, level, level_idx, visited
# reuses kernel_ad40439c44e64ee2b59b3b67bd098241

# block kernel 42
# arguments: #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#8677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8679 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #push_pull_condition#8679, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c698d03846114954b1cb11db6c7430fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],v4[]),1))
        v22[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v3[],finch_size(v5,0)),1)) * max(min(finch_size(v0,1),v6[]),1))
        v23[] := (v21[] <= v22[])
        return v7,v8,v9,v10,v4,v11,v12,v13,v2,v6,v14,v15,v16,v23,v0,v17,v5,v1,v18,v19,v20
    end
end)

# block kernel 43
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#11266 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_cfb59a04d6844b11942eef29222427f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[Finch.follow(v42),v40],v1[v42,v41]),!(v2[v41,v40]))
                    end
                    v20[v41,v40] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v13,v14,v2,v15,v16,v0,v17,v18,v19
    end
end)

# block kernel 44
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_b5b4b4c6329e4ac58b50cb86f4e60e53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[v41,v39]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v14,v15,v2,v16,v1,v0,v17,v18,v19
    end
end)

# block kernel 45
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_nnz#8619 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8579_use_dense#8617 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8579_to_sparse#8618 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_to_sparse#8618, ##frontier#8579_use_dense#8617, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_749d6a3f4e424765804da3db6fc61f3e

# block kernel 46
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_use_dense#8617 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8617, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_5f525bff9e334f279489fa82d1dd9af6

# block kernel 47
# arguments: #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#8684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8686 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier_alt#8589, #frontier_in_dense#8592, #push_pull_condition#8686, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cf4ce08b22b34184846dfaf25bab890e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],v4[]),1))
        v22[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v3[],finch_size(v5,0)),1)) * max(min(finch_size(v0,1),v6[]),1))
        v23[] := (v21[] <= v22[])
        return v7,v8,v9,v10,v11,v4,v12,v13,v14,v2,v6,v15,v16,v23,v0,v17,v5,v1,v18,v19,v20
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#11591 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_043ea6d47286468dba88ccb6f2c8bc5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[Finch.follow(v42),v40],v1[v42,v41]),!(v2[v41,v40]))
                    end
                    if !isequal(v21[],false)
                        v20[v41,v40] |= v21[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v13,v14,v2,v15,v16,v0,v17,v18,v19
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_40ea7810114f49a7b16f9bfd807c74d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        if !isequal(Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[v41,v39])),false)
                            v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[v41,v39]))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v14,v15,v2,v16,v1,v0,v17,v18,v19
    end
end)

# block kernel 50
# arguments: ##frontier#8579_stored#8620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_use_dense#8617 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8617, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_2f5d056124114d23a3ec9dcf9af436c4

# block kernel 51
# arguments: #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_use_dense#8617 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8617, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_3f533c8b18ea4213b744e136fec72ad2

# block kernel 52
# arguments: ##frontier#8579_use_dense#8617 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_b16d467d7f3448d18f70c25dbf4a41e7

# block kernel 53
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_stored#8703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8688 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#8691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8693 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #push_pull_condition#8693, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5314850e69764ae7a3df5a1886ec8ce9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min((finch_size(v0,1) - v2[]),finch_size(v3,0)),1)) * max(min(v4[],v5[]),1))
        v23[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v4[],finch_size(v6,0)),1)) * max(min((finch_size(v0,1) - v2[]),v7[]),1))
        v24[] := (v22[] <= v23[])
        return v8,v9,v10,v11,v12,v13,v5,v14,v3,v7,v15,v16,v17,v24,v18,v19,v6,v1,v20,v21,v0
    end
end)

# block kernel 54
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#11978 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_5f17dbfc5e5544d8b8e496d8bcd8798b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[Finch.follow(v42),v40],v1[v42,v41]),!(v2[v41,v40]))
                    end
                    v20[v41,v40] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v13,v14,v15,v16,v17,v0,v18,v19,v2
    end
end)

# block kernel 55
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_514be51aaa254ec5873959f344123782(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[Finch.follow(v41),v39]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v14,v15,v16,v17,v1,v0,v18,v19,v2
    end
end)

# block kernel 56
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_nnz#8623 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8579_use_dense#8621 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8579_to_sparse#8622 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_to_sparse#8622, ##frontier#8579_use_dense#8621, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_749d6a3f4e424765804da3db6fc61f3e

# block kernel 57
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_use_dense#8621 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8621, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_5f525bff9e334f279489fa82d1dd9af6

# block kernel 58
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_stored#8704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#8698 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8700 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier_alt#8589, #frontier_in_dense#8592, #push_pull_condition#8700, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fae8063898904749b8aaa2c7c8213111(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min((finch_size(v0,1) - v2[]),finch_size(v3,0)),1)) * max(min(v4[],v5[]),1))
        v23[] := ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v4[],finch_size(v6,0)),1)) * max(min((finch_size(v0,1) - v2[]),v7[]),1))
        v24[] := (v22[] <= v23[])
        return v8,v9,v10,v11,v12,v13,v14,v5,v15,v3,v7,v16,v17,v24,v18,v19,v6,v1,v20,v21,v0
    end
end)

# block kernel 59
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#12305 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_0d91df2e39f8457a9c42f094fcb0ef6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[Finch.follow(v42),v40],v1[v42,v41]),!(v2[v41,v40]))
                    end
                    if !isequal(v21[],false)
                        v20[v41,v40] |= v21[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v13,v14,v15,v16,v17,v0,v18,v19,v2
    end
end)

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_7a93e2bf3be14916ba1ea93a637a1659(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        if !isequal(Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[Finch.follow(v41),v39])),false)
                            v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),!(v2[Finch.follow(v41),v39]))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v14,v15,v16,v17,v1,v0,v18,v19,v2
    end
end)

# block kernel 61
# arguments: ##frontier#8579_stored#8624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_use_dense#8621 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8621, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_2f5d056124114d23a3ec9dcf9af436c4

# block kernel 62
# arguments: #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_use_dense#8621 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_use_dense#8621, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_3f533c8b18ea4213b744e136fec72ad2

# block kernel 63
# arguments: ##frontier#8579_use_dense#8621 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_b16d467d7f3448d18f70c25dbf4a41e7

# block kernel 64
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#8595 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#8593 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_to_sparse#8594, #frontier_use_dense#8593, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_7402120e13974ef3949a7cd8ad24a52e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v20 .= false
        for v42 = 1:v24
            for v43 = 1:v25
                v20[v43,v42] <<Finch.initwrite(false)>>= v0[v43,v42]
            end
        end
        v21 .= 0
        for v44 = 1:v24
            for v45 = 1:v25
                v21[] += !isequal(v0[v45,v44],false)
            end
        end
        v22[] := (v21[] > (0.1 * (finch_size(v20,0) * finch_size(v20,1))))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v20,v23,v22,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 65
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8593 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_use_dense#8593, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_9b6699c3b6934e96a3cf14ed0365c162(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                if !isequal(v0[v41,v40],false)
                    v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21,v18,v19,v20
    end
end)

# block kernel 66
# arguments: ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_19323c8336f74a7a839fd00c70244511(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    v20[v40,v39] <<Finch.initwrite(false)>>= v0[v40,v39]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15,v16,v20,v17,v18,v19
    end
end)

# block kernel 67
# arguments: #frontier_stored#8596 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8593 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_use_dense#8593, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2d72ad36239b43fb83bd7b71f06f6b7f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v16,v17,v18,v1,v19,v20,v21
    end
end)

# block kernel 68
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8593 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_use_dense#8593, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_6f03e8e1963f4b6fb0fef47d09fb001c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21,v14,v15,v16,v17,v0,v18,v19,v20
    end
end)

# block kernel 69
# arguments: #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#8595 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#8593 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_to_sparse#8594, #frontier_use_dense#8593, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_39d02d83eeac436cb27dc2ce5b644f60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v40,v41)
        v20 .= false
        for v42 = 1:v24
            for v43 = 1:v25
                v20[v43,v42] <<Finch.initwrite(false)>>= v0[v43,v42]
            end
        end
        v21 .= 0
        for v44 = 1:v40
            for v45 = 1:v41
                v21[] += !isequal(v20[v45,v44],false)
            end
        end
        v22[] := (v21[] > (0.1 * (finch_size(v20,0) * finch_size(v20,1))))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v20,v23,v22,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 70
# arguments: #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8593 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_use_dense#8593, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_f9cc62dffe5b449086d38589f067c231(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                if !isequal(v0[v41,v40],false)
                    v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v21,v18,v19,v20
    end
end)

# block kernel 71
# arguments: #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_233cb3ef32ff4acf931872fe356008ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    v20[v40,v39] <<Finch.initwrite(false)>>= v0[v40,v39]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v20,v17,v18,v19
    end
end)

# block kernel 72
# arguments: #frontier_stored#8596 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8593 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_use_dense#8593, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
# reuses kernel_2d72ad36239b43fb83bd7b71f06f6b7f

# block kernel 73
# arguments: #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8593 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_use_dense#8593, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_fd03e27e77bc4422a7b73b6c4f3b6b57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 74
# arguments: #frontier_use_dense#8593 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #frontier_use_dense#8593, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9e87dc8e99b04c1a84b899b5f5e0de1b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v0,v16,v17,v18,v19,v20,v1,v21
    end
end)

# block kernel 75
# arguments: #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_5009483941a44d0ebe5d9e77b41e53e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v41 = 1:v23
            for v42 = 1:v24
                v22[] |= v0[v42,v41]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20,v22,v21
    end
end)

# block kernel 76
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8649_stored#8650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8655_stored#8656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8661_stored#8662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8667_stored#8668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8673_stored#8675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8680_stored#8682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8687_stored#8689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8694_stored#8696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8579_alt#8605 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8579_in_dense#8608 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8649 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8589 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8592 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8649_stored#8650, ##G_T#8655_stored#8656, ##G_T#8661_stored#8662, ##G_T#8667_stored#8668, ##G_T#8673_stored#8675, ##G_T#8680_stored#8682, ##G_T#8687_stored#8689, ##G_T#8694_stored#8696, ##frontier#8579_alt#8605, ##frontier#8579_in_dense#8608, #G_T#8649, #G_stored#8651, #frontier#8579, #frontier_alt#8589, #frontier_in_dense#8592, #visited_alt#8597, #visited_in_dense#8600, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_c03e62fd169446fb82c4aa7db74bea69(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v41 = 1:v23
            for v42 = 1:v24
                v22[] |= v0[v42,v41]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v0,v19,v20,v22,v21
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
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))

function multi_source_bfs(G, S)
    local _init_arg_8582, _init_arg_8583, level, _init_arg_8584, _init_arg_8585, visited, frontier, level_idx, nonempty, _init_arg_8586, _init_arg_8587, _frontier_8579, _init_arg_8590, _init_arg_8591, _frontier_alt_8589, _frontier_in_dense_8592, _init_arg_8598, _init_arg_8599, _visited_alt_8597, _visited_in_dense_8600, _init_arg_8606, _init_arg_8607, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _visited_use_dense_8601, _visited_stored_8602, _push_pull_cost_8652, _push_pull_cost_8653, _push_pull_condition_8654, _short_circuit_9592, __frontier_8579_nnz_8611, __frontier_8579_use_dense_8609, __frontier_8579_to_sparse_8610, _push_pull_cost_8658, _push_pull_cost_8659, _push_pull_condition_8660, _short_circuit_9853, __frontier_8579_stored_8612, _visited_stored_8701, _push_pull_cost_8664, _push_pull_cost_8665, _push_pull_condition_8666, _short_circuit_10238, __frontier_8579_nnz_8615, __frontier_8579_use_dense_8613, __frontier_8579_to_sparse_8614, _visited_stored_8702, _push_pull_cost_8670, _push_pull_cost_8671, _push_pull_condition_8672, _short_circuit_10563, __frontier_8579_stored_8616, _visited_use_dense_8603, _visited_stored_8604, _frontier_stored_8674, _push_pull_cost_8677, _push_pull_cost_8678, _push_pull_condition_8679, _short_circuit_11266, __frontier_8579_nnz_8619, __frontier_8579_use_dense_8617, __frontier_8579_to_sparse_8618, _frontier_stored_8681, _push_pull_cost_8684, _push_pull_cost_8685, _push_pull_condition_8686, _short_circuit_11591, __frontier_8579_stored_8620, _visited_stored_8703, _frontier_stored_8688, _push_pull_cost_8691, _push_pull_cost_8692, _push_pull_condition_8693, _short_circuit_11978, __frontier_8579_nnz_8623, __frontier_8579_use_dense_8621, __frontier_8579_to_sparse_8622, _visited_stored_8704, _frontier_stored_8695, _push_pull_cost_8698, _push_pull_cost_8699, _push_pull_condition_8700, _short_circuit_12305, __frontier_8579_stored_8624, _frontier_nnz_8595, _frontier_use_dense_8593, _frontier_to_sparse_8594, _frontier_stored_8596
    glam_args = (G, S, )
    _init_arg_8582 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8583 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8582, _init_arg_8583, G, S, ) = kernel_f49cd9b1d3db4307bcc1bf2ed0b318c1(S, G, _init_arg_8582, _init_arg_8583)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_8582[]) * Int(_init_arg_8583[]))), Int(_init_arg_8583[])), Int(_init_arg_8582[])))
    _init_arg_8582 = glam_release!(_init_arg_8582, glam_args)
    _init_arg_8583 = glam_release!(_init_arg_8583, glam_args)
    _init_arg_8584 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8585 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8584, _init_arg_8585, G, S, level, ) = kernel_b7670b9b12d24a7fba90764715ee4d52(S, G, level, _init_arg_8584, _init_arg_8585)
    visited = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8584[]) * Int(_init_arg_8585[]))), Int(_init_arg_8585[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8584[]) + 1)), zeros(Bool, Int(_init_arg_8584[]) * Int(_init_arg_8585[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8584[])))
    _init_arg_8584 = glam_release!(_init_arg_8584, glam_args)
    _init_arg_8585 = glam_release!(_init_arg_8585, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8586 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8587 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8586, _init_arg_8587, G, frontier, level, level_idx, nonempty, visited, ) = kernel_e1ed0d5de3a3488a895799725db77ac0(S, G, level, visited, frontier, level_idx, nonempty, _init_arg_8586, _init_arg_8587, finch_size(S, 0), finch_size(S, 1), finch_size(frontier, 0), finch_size(frontier, 1))
    _frontier_8579 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8586[]) * Int(_init_arg_8587[]))), Int(_init_arg_8587[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8586[]) + 1)), zeros(Bool, Int(_init_arg_8586[]) * Int(_init_arg_8587[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8586[])))
    _init_arg_8586 = glam_release!(_init_arg_8586, glam_args)
    _init_arg_8587 = glam_release!(_init_arg_8587, glam_args)
    _init_arg_8590 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8591 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_8579, _init_arg_8590, _init_arg_8591, G, frontier, level, level_idx, nonempty, visited, ) = kernel_8e24676891e84dd8ac1647e09f6a7c7e(frontier, _frontier_8579, G, level, level_idx, nonempty, visited, _init_arg_8590, _init_arg_8591)
    _frontier_alt_8589 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8590[]) * Int(_init_arg_8591[]))), Int(_init_arg_8591[])), Int(_init_arg_8590[])))
    _init_arg_8590 = glam_release!(_init_arg_8590, glam_args)
    _init_arg_8591 = glam_release!(_init_arg_8591, glam_args)
    _frontier_in_dense_8592 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8598 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8599 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _init_arg_8598, _init_arg_8599, G, frontier, level, level_idx, nonempty, visited, ) = kernel_c7b48660596a462db241d63cee460887(visited, _frontier_8579, _frontier_alt_8589, G, frontier, level, level_idx, nonempty, _frontier_in_dense_8592, _init_arg_8598, _init_arg_8599)
    _visited_alt_8597 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8598[]) * Int(_init_arg_8599[]))), Int(_init_arg_8599[])), Int(_init_arg_8598[])))
    _init_arg_8598 = glam_release!(_init_arg_8598, glam_args)
    _init_arg_8599 = glam_release!(_init_arg_8599, glam_args)
    _visited_in_dense_8600 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_8589, _frontier_in_dense_8592, _init_arg_8606, _init_arg_8607, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, nonempty, visited, ) = kernel_241a0ed53fd347beb94922fec4c54a30(_frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_8600, _init_arg_8606, _init_arg_8607)
    _frontier_8579 = glam_release!(_frontier_8579, glam_args)
    __frontier_8579_alt_8605 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8606[]) * Int(_init_arg_8607[]))), Int(_init_arg_8607[])), Int(_init_arg_8606[])))
    _init_arg_8606 = glam_release!(_init_arg_8606, glam_args)
    _init_arg_8607 = glam_release!(_init_arg_8607, glam_args)
    __frontier_8579_in_dense_8608 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, nonempty, visited, ) = kernel_ed20e1f819424fee928de512647704f2(__frontier_8579_alt_8605, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, nonempty, visited, __frontier_8579_in_dense_8608)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
        nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, nonempty, visited, ) = kernel_5822063fb8b1431280c4c7bebef71679(level, frontier, level_idx, visited, G, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, _frontier_8579, nonempty, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1))
        _G_T_8649 = glam_transpose(G, (1, 0,))
        _G_stored_8651 = glam_dimension_size(G, 1)
        __G_T_8649_stored_8650 = glam_dimension_size(_G_T_8649, 1)
        __G_T_8655_stored_8656 = glam_dimension_size(_G_T_8649, 1)
        __G_T_8661_stored_8662 = glam_dimension_size(_G_T_8649, 1)
        __G_T_8667_stored_8668 = glam_dimension_size(_G_T_8649, 1)
        __G_T_8673_stored_8675 = glam_dimension_size(_G_T_8649, 1)
        __G_T_8680_stored_8682 = glam_dimension_size(_G_T_8649, 1)
        __G_T_8687_stored_8689 = glam_dimension_size(_G_T_8649, 1)
        __G_T_8694_stored_8696 = glam_dimension_size(_G_T_8649, 1)
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_8592[]
                (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_68e90042b7a843b08d750d02a4c83155(level, _frontier_alt_8589, level_idx, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, visited, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1))
                if _visited_in_dense_8600[]
                    _visited_in_dense_8600 = glam_release!(_visited_in_dense_8600, glam_args)
                    _visited_use_dense_8601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_use_dense_8601, G, frontier, level, level_idx, visited, ) = kernel_39386d6b8efe4252a36a517177007714(_visited_alt_8597, _frontier_alt_8589, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_in_dense_8592, G, frontier, level, level_idx, visited, _visited_use_dense_8601, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1))
                else
                    _visited_in_dense_8600 = glam_release!(_visited_in_dense_8600, glam_args)
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, G, frontier, level, level_idx, visited, ) = kernel_63591a79dcc5483e94461d1b60a7061e(visited, _frontier_alt_8589, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_in_dense_8592, _visited_alt_8597, G, frontier, level, level_idx, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1))
                    _visited_stored_8602 = glam_dimension_size(visited, 1)
                    _visited_use_dense_8601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_use_dense_8601, G, frontier, level, level_idx, visited, ) = kernel_b8eb4ec4ab254c5383afe7395fb81300(_visited_stored_8602, visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, G, frontier, level, level_idx, _visited_use_dense_8601)
                    _visited_stored_8602 = glam_release!(_visited_stored_8602, glam_args)
                    if _visited_use_dense_8601[]
                        _visited_alt_8597 = glam_release!(_visited_alt_8597, glam_args)
                        _visited_alt_8597 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_use_dense_8601, G, frontier, level, level_idx, visited, ) = kernel_ec0f4f4ada344fb29abed15212cd50ca(visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_use_dense_8601, G, frontier, level, level_idx, _visited_alt_8597, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
                _visited_in_dense_8600 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, _visited_use_dense_8601, G, frontier, level, level_idx, visited, ) = kernel_ad40439c44e64ee2b59b3b67bd098241(_visited_use_dense_8601, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, G, frontier, level, level_idx, visited, _visited_in_dense_8600)
                if _visited_use_dense_8601[]
                    _visited_use_dense_8601 = glam_release!(_visited_use_dense_8601, glam_args)
                    if __frontier_8579_in_dense_8608[]
                        __frontier_8579_in_dense_8608 = glam_release!(__frontier_8579_in_dense_8608, glam_args)
                        _push_pull_cost_8652 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8653 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8654 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _push_pull_condition_8654, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_128a8c23721f4289b14ae066da3b8869(_visited_alt_8597, _frontier_alt_8589, _G_T_8649, __G_T_8649_stored_8650, G, _G_stored_8651, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _frontier_8579, _frontier_in_dense_8592, _visited_in_dense_8600, frontier, level, level_idx, visited, _push_pull_cost_8652, _push_pull_cost_8653, _push_pull_condition_8654)
                        __frontier_8579_alt_8605 = glam_release!(__frontier_8579_alt_8605, glam_args)
                        _push_pull_cost_8652 = glam_release!(_push_pull_cost_8652, glam_args)
                        _push_pull_cost_8653 = glam_release!(_push_pull_cost_8653, glam_args)
                        if _push_pull_condition_8654[]
                            _push_pull_condition_8654 = glam_release!(_push_pull_condition_8654, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8589, 0), finch_size(_G_T_8649, 0), ))
                            _short_circuit_9592 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_1b4acab273ca42dc8714d7a9eb4bd3f9(_frontier_alt_8589, _G_T_8649, _visited_alt_8597, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_stored_8651, _frontier_8579, _frontier_in_dense_8592, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_alt_8605, _short_circuit_9592, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1), finch_size(_G_T_8649, 0))
                            _short_circuit_9592 = glam_release!(_short_circuit_9592, glam_args)
                        else
                            _push_pull_condition_8654 = glam_release!(_push_pull_condition_8654, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8589, 0), finch_size(G, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_b1a58f4f9c5b49ae9aa6602a1c85bd3d(_frontier_alt_8589, G, _visited_alt_8597, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_in_dense_8592, _visited_in_dense_8600, frontier, level, level_idx, visited, __frontier_8579_alt_8605, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1), finch_size(G, 1))
                        end
                        __frontier_8579_nnz_8611 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8579_use_dense_8609 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8579_to_sparse_8610 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_to_sparse_8610, __frontier_8579_use_dense_8609, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_749d6a3f4e424765804da3db6fc61f3e(__frontier_8579_alt_8605, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_nnz_8611, __frontier_8579_use_dense_8609, __frontier_8579_to_sparse_8610, finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1))
                        __frontier_8579_nnz_8611 = glam_release!(__frontier_8579_nnz_8611, glam_args)
                        if __frontier_8579_to_sparse_8610[]
                            __frontier_8579_to_sparse_8610 = glam_release!(__frontier_8579_to_sparse_8610, glam_args)
                            _frontier_8579 = glam_release!(_frontier_8579, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8609, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_5f525bff9e334f279489fa82d1dd9af6(__frontier_8579_alt_8605, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_use_dense_8609, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, _frontier_8579, finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1))
                        else
                            __frontier_8579_to_sparse_8610 = glam_release!(__frontier_8579_to_sparse_8610, glam_args)
                        end
                    else
                        __frontier_8579_in_dense_8608 = glam_release!(__frontier_8579_in_dense_8608, glam_args)
                        _push_pull_cost_8658 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8659 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _push_pull_condition_8660, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_f74d762e9289455381e6a0cd86707f63(_visited_alt_8597, _frontier_alt_8589, _G_T_8649, __G_T_8655_stored_8656, G, _G_stored_8651, __G_T_8649_stored_8650, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _frontier_in_dense_8592, _visited_in_dense_8600, frontier, level, level_idx, visited, _push_pull_cost_8658, _push_pull_cost_8659, _push_pull_condition_8660)
                        _frontier_8579 = glam_release!(_frontier_8579, glam_args)
                        _push_pull_cost_8658 = glam_release!(_push_pull_cost_8658, glam_args)
                        _push_pull_cost_8659 = glam_release!(_push_pull_cost_8659, glam_args)
                        if _push_pull_condition_8660[]
                            _push_pull_condition_8660 = glam_release!(_push_pull_condition_8660, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8589, 0), finch_size(_G_T_8649, 0), ))
                            _short_circuit_9853 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_1f93e9f1f87743729efd2b56d9e8d3e2(_frontier_alt_8589, _G_T_8649, _visited_alt_8597, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_stored_8651, _frontier_in_dense_8592, _visited_in_dense_8600, G, frontier, level, level_idx, visited, _frontier_8579, _short_circuit_9853, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1), finch_size(_G_T_8649, 0))
                            _short_circuit_9853 = glam_release!(_short_circuit_9853, glam_args)
                        else
                            _push_pull_condition_8660 = glam_release!(_push_pull_condition_8660, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8589, 0), finch_size(G, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_e6c9eae85d8a43b4a900b6023c4ee385(_frontier_alt_8589, G, _visited_alt_8597, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_in_dense_8592, _visited_in_dense_8600, frontier, level, level_idx, visited, _frontier_8579, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1), finch_size(G, 1))
                        end
                        __frontier_8579_stored_8612 = glam_dimension_size(_frontier_8579, 1)
                        __frontier_8579_use_dense_8609 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8609, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_2f5d056124114d23a3ec9dcf9af436c4(__frontier_8579_stored_8612, _frontier_8579, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_use_dense_8609)
                        __frontier_8579_stored_8612 = glam_release!(__frontier_8579_stored_8612, glam_args)
                        if __frontier_8579_use_dense_8609[]
                            __frontier_8579_alt_8605 = glam_release!(__frontier_8579_alt_8605, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8609, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_3f533c8b18ea4213b744e136fec72ad2(_frontier_8579, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_use_dense_8609, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_alt_8605, finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1))
                        end
                    end
                    __frontier_8579_in_dense_8608 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_b16d467d7f3448d18f70c25dbf4a41e7(__frontier_8579_use_dense_8609, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_in_dense_8608)
                    __frontier_8579_use_dense_8609 = glam_release!(__frontier_8579_use_dense_8609, glam_args)
                else
                    _visited_use_dense_8601 = glam_release!(_visited_use_dense_8601, glam_args)
                    if __frontier_8579_in_dense_8608[]
                        __frontier_8579_in_dense_8608 = glam_release!(__frontier_8579_in_dense_8608, glam_args)
                        _visited_stored_8701 = glam_dimension_size(visited, 1)
                        __frontier_8579_alt_8605 = glam_release!(__frontier_8579_alt_8605, glam_args)
                        _push_pull_cost_8664 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8665 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8666 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _push_pull_condition_8666, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_55302a45f885493784301e1412b65d38(visited, _frontier_alt_8589, _visited_stored_8701, _G_T_8649, __G_T_8661_stored_8662, G, _G_stored_8651, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _frontier_8579, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, frontier, level, level_idx, _push_pull_cost_8664, _push_pull_cost_8665, _push_pull_condition_8666)
                        _push_pull_cost_8664 = glam_release!(_push_pull_cost_8664, glam_args)
                        _push_pull_cost_8665 = glam_release!(_push_pull_cost_8665, glam_args)
                        _visited_stored_8701 = glam_release!(_visited_stored_8701, glam_args)
                        if _push_pull_condition_8666[]
                            _push_pull_condition_8666 = glam_release!(_push_pull_condition_8666, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8589, 0), finch_size(_G_T_8649, 0), ))
                            _short_circuit_10238 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_4c58e88a108546ceb42c4f7012625cbe(_frontier_alt_8589, _G_T_8649, visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_stored_8651, _frontier_8579, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, __frontier_8579_alt_8605, _short_circuit_10238, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1), finch_size(_G_T_8649, 0))
                            _short_circuit_10238 = glam_release!(_short_circuit_10238, glam_args)
                        else
                            _push_pull_condition_8666 = glam_release!(_push_pull_condition_8666, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8589, 0), finch_size(G, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_65a2ba921bc04cd48a7c0eb26520a716(_frontier_alt_8589, G, visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, frontier, level, level_idx, __frontier_8579_alt_8605, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1), finch_size(G, 1))
                        end
                        __frontier_8579_nnz_8615 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8579_use_dense_8613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8579_to_sparse_8614 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_to_sparse_8614, __frontier_8579_use_dense_8613, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_749d6a3f4e424765804da3db6fc61f3e(__frontier_8579_alt_8605, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_nnz_8615, __frontier_8579_use_dense_8613, __frontier_8579_to_sparse_8614, finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1))
                        __frontier_8579_nnz_8615 = glam_release!(__frontier_8579_nnz_8615, glam_args)
                        if __frontier_8579_to_sparse_8614[]
                            __frontier_8579_to_sparse_8614 = glam_release!(__frontier_8579_to_sparse_8614, glam_args)
                            _frontier_8579 = glam_release!(_frontier_8579, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8613, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_5f525bff9e334f279489fa82d1dd9af6(__frontier_8579_alt_8605, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_use_dense_8613, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, _frontier_8579, finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1))
                        else
                            __frontier_8579_to_sparse_8614 = glam_release!(__frontier_8579_to_sparse_8614, glam_args)
                        end
                    else
                        __frontier_8579_in_dense_8608 = glam_release!(__frontier_8579_in_dense_8608, glam_args)
                        _visited_stored_8702 = glam_dimension_size(visited, 1)
                        _frontier_8579 = glam_release!(_frontier_8579, glam_args)
                        _push_pull_cost_8670 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8671 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8672 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _push_pull_condition_8672, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_a4595cb35c3946a8bd53ff2e516173dd(visited, _frontier_alt_8589, _visited_stored_8702, _G_T_8649, __G_T_8667_stored_8668, G, _G_stored_8651, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, frontier, level, level_idx, _push_pull_cost_8670, _push_pull_cost_8671, _push_pull_condition_8672)
                        _push_pull_cost_8670 = glam_release!(_push_pull_cost_8670, glam_args)
                        _push_pull_cost_8671 = glam_release!(_push_pull_cost_8671, glam_args)
                        _visited_stored_8702 = glam_release!(_visited_stored_8702, glam_args)
                        if _push_pull_condition_8672[]
                            _push_pull_condition_8672 = glam_release!(_push_pull_condition_8672, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8589, 0), finch_size(_G_T_8649, 0), ))
                            _short_circuit_10563 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_23ceaeda1f1846838ffbd01db12975e8(_frontier_alt_8589, _G_T_8649, visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_stored_8651, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, _frontier_8579, _short_circuit_10563, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1), finch_size(_G_T_8649, 0))
                            _short_circuit_10563 = glam_release!(_short_circuit_10563, glam_args)
                        else
                            _push_pull_condition_8672 = glam_release!(_push_pull_condition_8672, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8589, 0), finch_size(G, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_fda15f40342a474da1c85e9529a33876(_frontier_alt_8589, G, visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, frontier, level, level_idx, _frontier_8579, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1), finch_size(G, 1))
                        end
                        __frontier_8579_stored_8616 = glam_dimension_size(_frontier_8579, 1)
                        __frontier_8579_use_dense_8613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8613, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_2f5d056124114d23a3ec9dcf9af436c4(__frontier_8579_stored_8616, _frontier_8579, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_use_dense_8613)
                        __frontier_8579_stored_8616 = glam_release!(__frontier_8579_stored_8616, glam_args)
                        if __frontier_8579_use_dense_8613[]
                            __frontier_8579_alt_8605 = glam_release!(__frontier_8579_alt_8605, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8613, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_3f533c8b18ea4213b744e136fec72ad2(_frontier_8579, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_use_dense_8613, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_alt_8605, finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1))
                        end
                    end
                    __frontier_8579_in_dense_8608 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_b16d467d7f3448d18f70c25dbf4a41e7(__frontier_8579_use_dense_8613, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_in_dense_8608)
                    __frontier_8579_use_dense_8613 = glam_release!(__frontier_8579_use_dense_8613, glam_args)
                end
            else
                (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_5e6abd7cccc94387a950aeea116e6700(level, frontier, level_idx, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, visited, finch_size(frontier, 0), finch_size(frontier, 1))
                if _visited_in_dense_8600[]
                    _visited_in_dense_8600 = glam_release!(_visited_in_dense_8600, glam_args)
                    _visited_use_dense_8603 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_use_dense_8603, G, frontier, level, level_idx, visited, ) = kernel_dad0fef1f80a4e66860c0038a8742e3a(_visited_alt_8597, frontier, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, G, level, level_idx, visited, _visited_use_dense_8603, finch_size(frontier, 0), finch_size(frontier, 1))
                else
                    _visited_in_dense_8600 = glam_release!(_visited_in_dense_8600, glam_args)
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, G, frontier, level, level_idx, visited, ) = kernel_d3159c7bdfbf49ee8688ed5e298850d9(visited, frontier, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, G, level, level_idx, finch_size(frontier, 0), finch_size(frontier, 1))
                    _visited_stored_8604 = glam_dimension_size(visited, 1)
                    _visited_use_dense_8603 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_use_dense_8603, G, frontier, level, level_idx, visited, ) = kernel_b8eb4ec4ab254c5383afe7395fb81300(_visited_stored_8604, visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, G, frontier, level, level_idx, _visited_use_dense_8603)
                    _visited_stored_8604 = glam_release!(_visited_stored_8604, glam_args)
                    if _visited_use_dense_8603[]
                        _visited_alt_8597 = glam_release!(_visited_alt_8597, glam_args)
                        _visited_alt_8597 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_use_dense_8603, G, frontier, level, level_idx, visited, ) = kernel_ec0f4f4ada344fb29abed15212cd50ca(visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_use_dense_8603, G, frontier, level, level_idx, _visited_alt_8597, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
                _visited_in_dense_8600 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, _visited_use_dense_8603, G, frontier, level, level_idx, visited, ) = kernel_ad40439c44e64ee2b59b3b67bd098241(_visited_use_dense_8603, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, G, frontier, level, level_idx, visited, _visited_in_dense_8600)
                if _visited_use_dense_8603[]
                    _visited_use_dense_8603 = glam_release!(_visited_use_dense_8603, glam_args)
                    if __frontier_8579_in_dense_8608[]
                        __frontier_8579_in_dense_8608 = glam_release!(__frontier_8579_in_dense_8608, glam_args)
                        _frontier_stored_8674 = glam_dimension_size(frontier, 1)
                        __frontier_8579_alt_8605 = glam_release!(__frontier_8579_alt_8605, glam_args)
                        _push_pull_cost_8677 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8678 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8679 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _push_pull_condition_8679, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_c698d03846114954b1cb11db6c7430fd(_visited_alt_8597, frontier, _G_T_8649, _frontier_stored_8674, __G_T_8673_stored_8675, G, _G_stored_8651, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_in_dense_8600, level, level_idx, visited, _push_pull_cost_8677, _push_pull_cost_8678, _push_pull_condition_8679)
                        _frontier_stored_8674 = glam_release!(_frontier_stored_8674, glam_args)
                        _push_pull_cost_8677 = glam_release!(_push_pull_cost_8677, glam_args)
                        _push_pull_cost_8678 = glam_release!(_push_pull_cost_8678, glam_args)
                        if _push_pull_condition_8679[]
                            _push_pull_condition_8679 = glam_release!(_push_pull_condition_8679, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(_G_T_8649, 0), ))
                            _short_circuit_11266 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_cfb59a04d6844b11942eef29222427f7(frontier, _G_T_8649, _visited_alt_8597, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_in_dense_8600, G, level, level_idx, visited, __frontier_8579_alt_8605, _short_circuit_11266, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8649, 0))
                            _short_circuit_11266 = glam_release!(_short_circuit_11266, glam_args)
                        else
                            _push_pull_condition_8679 = glam_release!(_push_pull_condition_8679, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_b5b4b4c6329e4ac58b50cb86f4e60e53(frontier, G, _visited_alt_8597, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_in_dense_8600, level, level_idx, visited, __frontier_8579_alt_8605, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        end
                        __frontier_8579_nnz_8619 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8579_use_dense_8617 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8579_to_sparse_8618 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_to_sparse_8618, __frontier_8579_use_dense_8617, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_749d6a3f4e424765804da3db6fc61f3e(__frontier_8579_alt_8605, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_nnz_8619, __frontier_8579_use_dense_8617, __frontier_8579_to_sparse_8618, finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1))
                        __frontier_8579_nnz_8619 = glam_release!(__frontier_8579_nnz_8619, glam_args)
                        if __frontier_8579_to_sparse_8618[]
                            __frontier_8579_to_sparse_8618 = glam_release!(__frontier_8579_to_sparse_8618, glam_args)
                            _frontier_8579 = glam_release!(_frontier_8579, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8617, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_5f525bff9e334f279489fa82d1dd9af6(__frontier_8579_alt_8605, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_use_dense_8617, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, _frontier_8579, finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1))
                        else
                            __frontier_8579_to_sparse_8618 = glam_release!(__frontier_8579_to_sparse_8618, glam_args)
                        end
                    else
                        __frontier_8579_in_dense_8608 = glam_release!(__frontier_8579_in_dense_8608, glam_args)
                        _frontier_stored_8681 = glam_dimension_size(frontier, 1)
                        _frontier_8579 = glam_release!(_frontier_8579, glam_args)
                        _push_pull_cost_8684 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8685 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _push_pull_condition_8686, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_cf4ce08b22b34184846dfaf25bab890e(_visited_alt_8597, frontier, _G_T_8649, _frontier_stored_8681, __G_T_8680_stored_8682, G, _G_stored_8651, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _frontier_alt_8589, _frontier_in_dense_8592, _visited_in_dense_8600, level, level_idx, visited, _push_pull_cost_8684, _push_pull_cost_8685, _push_pull_condition_8686)
                        _frontier_stored_8681 = glam_release!(_frontier_stored_8681, glam_args)
                        _push_pull_cost_8684 = glam_release!(_push_pull_cost_8684, glam_args)
                        _push_pull_cost_8685 = glam_release!(_push_pull_cost_8685, glam_args)
                        if _push_pull_condition_8686[]
                            _push_pull_condition_8686 = glam_release!(_push_pull_condition_8686, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_8649, 0), ))
                            _short_circuit_11591 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_043ea6d47286468dba88ccb6f2c8bc5b(frontier, _G_T_8649, _visited_alt_8597, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_in_dense_8600, G, level, level_idx, visited, _frontier_8579, _short_circuit_11591, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8649, 0))
                            _short_circuit_11591 = glam_release!(_short_circuit_11591, glam_args)
                        else
                            _push_pull_condition_8686 = glam_release!(_push_pull_condition_8686, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_40ea7810114f49a7b16f9bfd807c74d0(frontier, G, _visited_alt_8597, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_in_dense_8600, level, level_idx, visited, _frontier_8579, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        end
                        __frontier_8579_stored_8620 = glam_dimension_size(_frontier_8579, 1)
                        __frontier_8579_use_dense_8617 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8617, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_2f5d056124114d23a3ec9dcf9af436c4(__frontier_8579_stored_8620, _frontier_8579, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_use_dense_8617)
                        __frontier_8579_stored_8620 = glam_release!(__frontier_8579_stored_8620, glam_args)
                        if __frontier_8579_use_dense_8617[]
                            __frontier_8579_alt_8605 = glam_release!(__frontier_8579_alt_8605, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8617, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_3f533c8b18ea4213b744e136fec72ad2(_frontier_8579, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_use_dense_8617, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_alt_8605, finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1))
                        end
                    end
                    __frontier_8579_in_dense_8608 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_b16d467d7f3448d18f70c25dbf4a41e7(__frontier_8579_use_dense_8617, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_in_dense_8608)
                    __frontier_8579_use_dense_8617 = glam_release!(__frontier_8579_use_dense_8617, glam_args)
                else
                    _visited_use_dense_8603 = glam_release!(_visited_use_dense_8603, glam_args)
                    if __frontier_8579_in_dense_8608[]
                        __frontier_8579_in_dense_8608 = glam_release!(__frontier_8579_in_dense_8608, glam_args)
                        _visited_stored_8703 = glam_dimension_size(visited, 1)
                        __frontier_8579_alt_8605 = glam_release!(__frontier_8579_alt_8605, glam_args)
                        _frontier_stored_8688 = glam_dimension_size(frontier, 1)
                        _push_pull_cost_8691 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8692 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8693 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _push_pull_condition_8693, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_5314850e69764ae7a3df5a1886ec8ce9(visited, frontier, _visited_stored_8703, _G_T_8649, _frontier_stored_8688, __G_T_8687_stored_8689, G, _G_stored_8651, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8694_stored_8696, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, level, level_idx, _push_pull_cost_8691, _push_pull_cost_8692, _push_pull_condition_8693)
                        _frontier_stored_8688 = glam_release!(_frontier_stored_8688, glam_args)
                        _push_pull_cost_8691 = glam_release!(_push_pull_cost_8691, glam_args)
                        _push_pull_cost_8692 = glam_release!(_push_pull_cost_8692, glam_args)
                        _visited_stored_8703 = glam_release!(_visited_stored_8703, glam_args)
                        if _push_pull_condition_8693[]
                            _push_pull_condition_8693 = glam_release!(_push_pull_condition_8693, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(_G_T_8649, 0), ))
                            _short_circuit_11978 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_5f17dbfc5e5544d8b8e496d8bcd8798b(frontier, _G_T_8649, visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, level, level_idx, __frontier_8579_alt_8605, _short_circuit_11978, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8649, 0))
                            _short_circuit_11978 = glam_release!(_short_circuit_11978, glam_args)
                        else
                            _push_pull_condition_8693 = glam_release!(_push_pull_condition_8693, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_514be51aaa254ec5873959f344123782(frontier, G, visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, level, level_idx, __frontier_8579_alt_8605, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        end
                        __frontier_8579_nnz_8623 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8579_use_dense_8621 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8579_to_sparse_8622 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_to_sparse_8622, __frontier_8579_use_dense_8621, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_749d6a3f4e424765804da3db6fc61f3e(__frontier_8579_alt_8605, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_nnz_8623, __frontier_8579_use_dense_8621, __frontier_8579_to_sparse_8622, finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1))
                        __frontier_8579_nnz_8623 = glam_release!(__frontier_8579_nnz_8623, glam_args)
                        if __frontier_8579_to_sparse_8622[]
                            __frontier_8579_to_sparse_8622 = glam_release!(__frontier_8579_to_sparse_8622, glam_args)
                            _frontier_8579 = glam_release!(_frontier_8579, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8621, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_5f525bff9e334f279489fa82d1dd9af6(__frontier_8579_alt_8605, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_use_dense_8621, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, _frontier_8579, finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1))
                        else
                            __frontier_8579_to_sparse_8622 = glam_release!(__frontier_8579_to_sparse_8622, glam_args)
                        end
                    else
                        __frontier_8579_in_dense_8608 = glam_release!(__frontier_8579_in_dense_8608, glam_args)
                        _visited_stored_8704 = glam_dimension_size(visited, 1)
                        _frontier_8579 = glam_release!(_frontier_8579, glam_args)
                        _frontier_stored_8695 = glam_dimension_size(frontier, 1)
                        _push_pull_cost_8698 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8699 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8700 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _push_pull_condition_8700, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_fae8063898904749b8aaa2c7c8213111(visited, frontier, _visited_stored_8704, _G_T_8649, _frontier_stored_8695, __G_T_8694_stored_8696, G, _G_stored_8651, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __frontier_8579_alt_8605, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, level, level_idx, _push_pull_cost_8698, _push_pull_cost_8699, _push_pull_condition_8700)
                        _frontier_stored_8695 = glam_release!(_frontier_stored_8695, glam_args)
                        _push_pull_cost_8698 = glam_release!(_push_pull_cost_8698, glam_args)
                        _push_pull_cost_8699 = glam_release!(_push_pull_cost_8699, glam_args)
                        _visited_stored_8704 = glam_release!(_visited_stored_8704, glam_args)
                        if _push_pull_condition_8700[]
                            _push_pull_condition_8700 = glam_release!(_push_pull_condition_8700, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_8649, 0), ))
                            _short_circuit_12305 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_0d91df2e39f8457a9c42f094fcb0ef6c(frontier, _G_T_8649, visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, level, level_idx, _frontier_8579, _short_circuit_12305, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8649, 0))
                            _short_circuit_12305 = glam_release!(_short_circuit_12305, glam_args)
                        else
                            _push_pull_condition_8700 = glam_release!(_push_pull_condition_8700, glam_args)
                            _frontier_8579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_7a93e2bf3be14916ba1ea93a637a1659(frontier, G, visited, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, level, level_idx, _frontier_8579, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        end
                        __frontier_8579_stored_8624 = glam_dimension_size(_frontier_8579, 1)
                        __frontier_8579_use_dense_8621 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8621, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_2f5d056124114d23a3ec9dcf9af436c4(__frontier_8579_stored_8624, _frontier_8579, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_use_dense_8621)
                        __frontier_8579_stored_8624 = glam_release!(__frontier_8579_stored_8624, glam_args)
                        if __frontier_8579_use_dense_8621[]
                            __frontier_8579_alt_8605 = glam_release!(__frontier_8579_alt_8605, glam_args)
                            __frontier_8579_alt_8605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1), ))
                            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_use_dense_8621, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_3f533c8b18ea4213b744e136fec72ad2(_frontier_8579, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_use_dense_8621, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_alt_8605, finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1))
                        end
                    end
                    __frontier_8579_in_dense_8608 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_b16d467d7f3448d18f70c25dbf4a41e7(__frontier_8579_use_dense_8621, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, __frontier_8579_in_dense_8608)
                    __frontier_8579_use_dense_8621 = glam_release!(__frontier_8579_use_dense_8621, glam_args)
                end
            end
            if __frontier_8579_in_dense_8608[]
                if _frontier_in_dense_8592[]
                    _frontier_in_dense_8592 = glam_release!(_frontier_in_dense_8592, glam_args)
                    _frontier_alt_8589 = glam_release!(_frontier_alt_8589, glam_args)
                    _frontier_alt_8589 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1), ))
                    _frontier_nnz_8595 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_8593 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_to_sparse_8594, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_7402120e13974ef3949a7cd8ad24a52e(__frontier_8579_alt_8605, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, _frontier_alt_8589, _frontier_nnz_8595, _frontier_use_dense_8593, _frontier_to_sparse_8594, finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1))
                    _frontier_nnz_8595 = glam_release!(_frontier_nnz_8595, glam_args)
                    if _frontier_to_sparse_8594[]
                        _frontier_to_sparse_8594 = glam_release!(_frontier_to_sparse_8594, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1), ))
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_9b6699c3b6934e96a3cf14ed0365c162(__frontier_8579_alt_8605, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, level, level_idx, visited, frontier, finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1))
                    else
                        _frontier_to_sparse_8594 = glam_release!(_frontier_to_sparse_8594, glam_args)
                    end
                else
                    _frontier_in_dense_8592 = glam_release!(_frontier_in_dense_8592, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1), ))
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_19323c8336f74a7a839fd00c70244511(__frontier_8579_alt_8605, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _visited_alt_8597, _visited_in_dense_8600, G, level, level_idx, visited, frontier, finch_size(__frontier_8579_alt_8605, 0), finch_size(__frontier_8579_alt_8605, 1))
                    _frontier_stored_8596 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_8593 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_2d72ad36239b43fb83bd7b71f06f6b7f(_frontier_stored_8596, frontier, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _visited_alt_8597, _visited_in_dense_8600, G, level, level_idx, visited, _frontier_use_dense_8593)
                    _frontier_stored_8596 = glam_release!(_frontier_stored_8596, glam_args)
                    if _frontier_use_dense_8593[]
                        _frontier_alt_8589 = glam_release!(_frontier_alt_8589, glam_args)
                        _frontier_alt_8589 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(frontier, 1), ))
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_6f03e8e1963f4b6fb0fef47d09fb001c(frontier, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, level, level_idx, visited, _frontier_alt_8589, finch_size(frontier, 0), finch_size(frontier, 1))
                    end
                end
            else
                if _frontier_in_dense_8592[]
                    _frontier_in_dense_8592 = glam_release!(_frontier_in_dense_8592, glam_args)
                    _frontier_alt_8589 = glam_release!(_frontier_alt_8589, glam_args)
                    _frontier_alt_8589 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1), ))
                    _frontier_nnz_8595 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_8593 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_to_sparse_8594, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_39d02d83eeac436cb27dc2ce5b644f60(_frontier_8579, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, _frontier_alt_8589, _frontier_nnz_8595, _frontier_use_dense_8593, _frontier_to_sparse_8594, finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1), finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1))
                    _frontier_nnz_8595 = glam_release!(_frontier_nnz_8595, glam_args)
                    if _frontier_to_sparse_8594[]
                        _frontier_to_sparse_8594 = glam_release!(_frontier_to_sparse_8594, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1), ))
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_f9cc62dffe5b449086d38589f067c231(_frontier_alt_8589, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, level, level_idx, visited, frontier, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1))
                    else
                        _frontier_to_sparse_8594 = glam_release!(_frontier_to_sparse_8594, glam_args)
                    end
                else
                    _frontier_in_dense_8592 = glam_release!(_frontier_in_dense_8592, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1), ))
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_233cb3ef32ff4acf931872fe356008ef(_frontier_8579, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_alt_8589, _visited_alt_8597, _visited_in_dense_8600, G, level, level_idx, visited, frontier, finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1))
                    _frontier_stored_8596 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_8593 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_2d72ad36239b43fb83bd7b71f06f6b7f(_frontier_stored_8596, frontier, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _visited_alt_8597, _visited_in_dense_8600, G, level, level_idx, visited, _frontier_use_dense_8593)
                    _frontier_stored_8596 = glam_release!(_frontier_stored_8596, glam_args)
                    if _frontier_use_dense_8593[]
                        _frontier_alt_8589 = glam_release!(_frontier_alt_8589, glam_args)
                        _frontier_alt_8589 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1), ))
                        (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_fd03e27e77bc4422a7b73b6c4f3b6b57(_frontier_8579, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, _frontier_alt_8589, finch_size(_frontier_8579, 0), finch_size(_frontier_8579, 1))
                    end
                end
            end
            _frontier_in_dense_8592 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _frontier_use_dense_8593, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, ) = kernel_9e87dc8e99b04c1a84b899b5f5e0de1b(_frontier_use_dense_8593, level_idx, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, visited, _frontier_in_dense_8592)
            if _frontier_use_dense_8593[]
                _frontier_use_dense_8593 = glam_release!(_frontier_use_dense_8593, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, nonempty, visited, ) = kernel_5009483941a44d0ebe5d9e77b41e53e2(_frontier_alt_8589, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_8589, 0), finch_size(_frontier_alt_8589, 1))
            else
                _frontier_use_dense_8593 = glam_release!(_frontier_use_dense_8593, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, frontier, level, level_idx, nonempty, visited, ) = kernel_c03e62fd169446fb82c4aa7db74bea69(frontier, __G_T_8649_stored_8650, __G_T_8655_stored_8656, __G_T_8661_stored_8662, __G_T_8667_stored_8668, __G_T_8673_stored_8675, __G_T_8680_stored_8682, __G_T_8687_stored_8689, __G_T_8694_stored_8696, __frontier_8579_alt_8605, __frontier_8579_in_dense_8608, _G_T_8649, _G_stored_8651, _frontier_8579, _frontier_alt_8589, _frontier_in_dense_8592, _visited_alt_8597, _visited_in_dense_8600, G, level, level_idx, visited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_8579_alt_8605 = glam_release!(__frontier_8579_alt_8605, glam_args)
    _frontier_8579 = glam_release!(_frontier_8579, glam_args)
    _frontier_alt_8589 = glam_release!(_frontier_alt_8589, glam_args)
    _visited_alt_8597 = glam_release!(_visited_alt_8597, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    visited = glam_release!(visited, glam_args)
    if _frontier_in_dense_8592[]
        _frontier_in_dense_8592 = glam_release!(_frontier_in_dense_8592, glam_args)
    else
        _frontier_in_dense_8592 = glam_release!(_frontier_in_dense_8592, glam_args)
    end
    if _visited_in_dense_8600[]
        _visited_in_dense_8600 = glam_release!(_visited_in_dense_8600, glam_args)
    else
        _visited_in_dense_8600 = glam_release!(_visited_in_dense_8600, glam_args)
    end
    if __frontier_8579_in_dense_8608[]
        __frontier_8579_in_dense_8608 = glam_release!(__frontier_8579_in_dense_8608, glam_args)
    else
        __frontier_8579_in_dense_8608 = glam_release!(__frontier_8579_in_dense_8608, glam_args)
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
