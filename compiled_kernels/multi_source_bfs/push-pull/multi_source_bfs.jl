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

# block kernel 0
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#8568 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8569 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8568, #init_arg#8569, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_66cb3bf36d83429cb4df15a8ba477c8b(v0,v1,v2,v3)
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3[] <<Finch.initwrite(0)>>= finch_size(v1,0)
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
    Finch.@finch_kernel function kernel_4214e8893c2b4e00934daa49f28ce7e9(v0,v1,v2,v3,v4)
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v4[] <<Finch.initwrite(0)>>= finch_size(v1,0)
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
    Finch.@finch_kernel function kernel_910174f7b5824e5baf7ef7764405ebe2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v17,v18)
        v4 .= false
        for v19 = 1:v9
            for v20 = 1:v10
                if !isequal(v0[v20,v19],false)
                    v4[v20,v19] <<Finch.initwrite(false)>>= v0[v20,v19]
                end
            end
        end
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        for v21 = 1:v17
            for v22 = 1:v18
                v6[] |= v4[v22,v21]
            end
        end
        v7[] <<Finch.initwrite(0)>>= finch_size(v4,0)
        v8[] <<Finch.initwrite(0)>>= finch_size(v4,1)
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
    Finch.@finch_kernel function kernel_41fc6ee1afc741e0aade075ad8a52568(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,1)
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
    Finch.@finch_kernel function kernel_a57bb20680784890b71aa329990376d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] <<Finch.initwrite(false)>>= false
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,1)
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
    Finch.@finch_kernel function kernel_a9a21fa834bf485d97e1b9bc3a97ab22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10[] <<Finch.initwrite(false)>>= false
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,1)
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
    Finch.@finch_kernel function kernel_8a59ce77a44341d8a02b88a94db08a27(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] <<Finch.initwrite(false)>>= false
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
    Finch.@finch_kernel function kernel_c0fce71c28f9472082e9bfc302b85ce3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16,v20,v27,v28)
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
    Finch.@finch_kernel function kernel_b5e61ef8c9d345ed9d85b0a89f2e18d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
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
    Finch.@finch_kernel function kernel_6526b90e78aa42ed8d80b58371ba8b4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= v1[v29,v28]
            end
        end
        v11[] <<Finch.initwrite(false)>>= true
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
    Finch.@finch_kernel function kernel_d5a6bbb34ba74938b619cf9a568be851(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13,v14)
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
    Finch.@finch_kernel function kernel_094a22a8b7054e65967efdc7d8856b0e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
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
    Finch.@finch_kernel function kernel_bd6fd6ccbe19463ba6e3b9099831bd9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_acaa8bbfaaec45c3aef98e7125d42c14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_75c958036730433083f9ae5dcf425eba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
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
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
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
    Finch.@finch_kernel function kernel_f94dea5b37ef4f92881e8daa4a21d90b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_caff0ea613c94585a96afbbc86f71200(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
    Finch.@finch_kernel function kernel_c19e03e4bce74eabb9541065baea98a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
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
    Finch.@finch_kernel function kernel_ab2533d664bd4c09b112a92a5f218f27(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_9527b16228614d688d322663b31e8b16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_818817d3b903452bb57f21d5852c5130(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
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
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 21
# arguments: ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8599 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8599, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_f94dea5b37ef4f92881e8daa4a21d90b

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
    Finch.@finch_kernel function kernel_5fc4296fdade4652a5560666a42d3d81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# reuses kernel_c19e03e4bce74eabb9541065baea98a7

# block kernel 24
# arguments: #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8599 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8599, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_ab2533d664bd4c09b112a92a5f218f27

# block kernel 25
# arguments: ##frontier#8565_use_dense#8599 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_9527b16228614d688d322663b31e8b16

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
    Finch.@finch_kernel function kernel_c88e14d8497a4833a4dffb1b8b8297b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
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
    Finch.@finch_kernel function kernel_cebf710ee4ca4a3babf2ac1b191a6663(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= v1[v29,v28]
            end
        end
        v11[] <<Finch.initwrite(false)>>= true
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
    Finch.@finch_kernel function kernel_7ed306b2a9044c808c06184a93df20a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13,v14)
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
# reuses kernel_094a22a8b7054e65967efdc7d8856b0e

# block kernel 30
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#8589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_use_dense#8589, G, frontier, level, level_idx, visited
# reuses kernel_bd6fd6ccbe19463ba6e3b9099831bd9a

# block kernel 31
# arguments: #visited_use_dense#8589 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, #visited_use_dense#8589, G, frontier, level, level_idx, visited
# reuses kernel_acaa8bbfaaec45c3aef98e7125d42c14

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
    Finch.@finch_kernel function kernel_eb5c9dd7f9734d50ab30c0aa07cef565(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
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
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 33
# arguments: ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8603, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_f94dea5b37ef4f92881e8daa4a21d90b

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
    Finch.@finch_kernel function kernel_70543011bf1841ca8c0ff2d361c61579(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# reuses kernel_c19e03e4bce74eabb9541065baea98a7

# block kernel 36
# arguments: #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8603, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_ab2533d664bd4c09b112a92a5f218f27

# block kernel 37
# arguments: ##frontier#8565_use_dense#8603 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_9527b16228614d688d322663b31e8b16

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
    Finch.@finch_kernel function kernel_ea28ec43a337441b8e5e41875e307f3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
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
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 39
# arguments: ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8607 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8607, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_f94dea5b37ef4f92881e8daa4a21d90b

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
    Finch.@finch_kernel function kernel_3a53661b4a68469482afde0f856adc49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# reuses kernel_c19e03e4bce74eabb9541065baea98a7

# block kernel 42
# arguments: #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_use_dense#8607 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_use_dense#8607, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_ab2533d664bd4c09b112a92a5f218f27

# block kernel 43
# arguments: ##frontier#8565_use_dense#8607 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8565_alt#8591 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8565 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8575 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8578 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#8583 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#8586 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8565_in_dense#8594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8565_alt#8591, ##frontier#8565_in_dense#8594, #frontier#8565, #frontier_alt#8575, #frontier_in_dense#8578, #visited_alt#8583, #visited_in_dense#8586, G, frontier, level, level_idx, visited
# reuses kernel_9527b16228614d688d322663b31e8b16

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
    Finch.@finch_kernel function kernel_91069584a9a24d78b1db02390b917016(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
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
    Finch.@finch_kernel function kernel_5a7bf03719364183b0309df8fab74a2b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_ac70fba1c696402dae07a797d29de28e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_280a4ab805a24a77bb0eb264a3ee0b62(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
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
    Finch.@finch_kernel function kernel_ae11732c0ffd4e4cb6f3e8fde50165ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_490bd156c2b04a3b979c26ed1b6d1e08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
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
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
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
    Finch.@finch_kernel function kernel_1257d5f40e9e4a1e96e9fb93dc594d9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_624335bca07341c091560d94f342c380(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# reuses kernel_280a4ab805a24a77bb0eb264a3ee0b62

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
    Finch.@finch_kernel function kernel_2f06b7ab2a144552847698c68f1a98e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_820c5cda959d42a194f31b85e4c97f52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_691b0fcdeab441b9b02448ee83b307e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
    Finch.@finch_kernel function kernel_07e4630b496e4304a45d2ea5fe05094f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                v12[] |= v0[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v12,v11
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))

function multi_source_bfs(G, S)
    local _init_arg_8568, _init_arg_8569, level, _init_arg_8570, _init_arg_8571, visited, frontier, level_idx, nonempty, _init_arg_8572, _init_arg_8573, _frontier_8565, _init_arg_8576, _init_arg_8577, _frontier_alt_8575, _frontier_in_dense_8578, _init_arg_8584, _init_arg_8585, _visited_alt_8583, _visited_in_dense_8586, _init_arg_8592, _init_arg_8593, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _visited_use_dense_8587, _visited_stored_8588, __frontier_8565_nnz_8597, __frontier_8565_use_dense_8595, __frontier_8565_to_sparse_8596, __frontier_8565_stored_8598, __frontier_8565_nnz_8601, __frontier_8565_use_dense_8599, __frontier_8565_to_sparse_8600, __frontier_8565_stored_8602, _visited_use_dense_8589, _visited_stored_8590, __frontier_8565_nnz_8605, __frontier_8565_use_dense_8603, __frontier_8565_to_sparse_8604, __frontier_8565_stored_8606, __frontier_8565_nnz_8609, __frontier_8565_use_dense_8607, __frontier_8565_to_sparse_8608, __frontier_8565_stored_8610, _frontier_nnz_8581, _frontier_use_dense_8579, _frontier_to_sparse_8580, _frontier_stored_8582
    glam_args = (G, S, )
    _init_arg_8568 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8569 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8568, _init_arg_8569, G, S, ) = kernel_66cb3bf36d83429cb4df15a8ba477c8b(S, G, _init_arg_8568, _init_arg_8569)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_8568[]) * Int(_init_arg_8569[]))), Int(_init_arg_8569[])), Int(_init_arg_8568[])))
    _init_arg_8568 = glam_release!(_init_arg_8568, glam_args)
    _init_arg_8569 = glam_release!(_init_arg_8569, glam_args)
    _init_arg_8570 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8571 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8570, _init_arg_8571, G, S, level, ) = kernel_4214e8893c2b4e00934daa49f28ce7e9(S, G, level, _init_arg_8570, _init_arg_8571)
    visited = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8570[]) * Int(_init_arg_8571[]))), Int(_init_arg_8571[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8570[]) + 1)), zeros(Bool, Int(_init_arg_8570[]) * Int(_init_arg_8571[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8570[])))
    _init_arg_8570 = glam_release!(_init_arg_8570, glam_args)
    _init_arg_8571 = glam_release!(_init_arg_8571, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8572 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8573 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8572, _init_arg_8573, G, frontier, level, level_idx, nonempty, visited, ) = kernel_910174f7b5824e5baf7ef7764405ebe2(S, G, level, visited, frontier, level_idx, nonempty, _init_arg_8572, _init_arg_8573, finch_size(S, 0), finch_size(S, 1), finch_size(frontier, 0), finch_size(frontier, 1))
    _frontier_8565 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8572[]) * Int(_init_arg_8573[]))), Int(_init_arg_8573[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8572[]) + 1)), zeros(Bool, Int(_init_arg_8572[]) * Int(_init_arg_8573[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8572[])))
    _init_arg_8572 = glam_release!(_init_arg_8572, glam_args)
    _init_arg_8573 = glam_release!(_init_arg_8573, glam_args)
    _init_arg_8576 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8577 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_8565, _init_arg_8576, _init_arg_8577, G, frontier, level, level_idx, nonempty, visited, ) = kernel_41fc6ee1afc741e0aade075ad8a52568(frontier, _frontier_8565, G, level, level_idx, nonempty, visited, _init_arg_8576, _init_arg_8577)
    _frontier_alt_8575 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8576[]) * Int(_init_arg_8577[]))), Int(_init_arg_8577[])), Int(_init_arg_8576[])))
    _init_arg_8576 = glam_release!(_init_arg_8576, glam_args)
    _init_arg_8577 = glam_release!(_init_arg_8577, glam_args)
    _frontier_in_dense_8578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8584 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8585 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _init_arg_8584, _init_arg_8585, G, frontier, level, level_idx, nonempty, visited, ) = kernel_a57bb20680784890b71aa329990376d0(visited, _frontier_8565, _frontier_alt_8575, G, frontier, level, level_idx, nonempty, _frontier_in_dense_8578, _init_arg_8584, _init_arg_8585)
    _visited_alt_8583 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8584[]) * Int(_init_arg_8585[]))), Int(_init_arg_8585[])), Int(_init_arg_8584[])))
    _init_arg_8584 = glam_release!(_init_arg_8584, glam_args)
    _init_arg_8585 = glam_release!(_init_arg_8585, glam_args)
    _visited_in_dense_8586 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8592 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8593 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_8575, _frontier_in_dense_8578, _init_arg_8592, _init_arg_8593, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, ) = kernel_a9a21fa834bf485d97e1b9bc3a97ab22(_frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_8586, _init_arg_8592, _init_arg_8593)
    _frontier_8565 = glam_release!(_frontier_8565, glam_args)
    __frontier_8565_alt_8591 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8592[]) * Int(_init_arg_8593[]))), Int(_init_arg_8593[])), Int(_init_arg_8592[])))
    _init_arg_8592 = glam_release!(_init_arg_8592, glam_args)
    _init_arg_8593 = glam_release!(_init_arg_8593, glam_args)
    __frontier_8565_in_dense_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, ) = kernel_8a59ce77a44341d8a02b88a94db08a27(__frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, __frontier_8565_in_dense_8594)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
        nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, ) = kernel_c0fce71c28f9472082e9bfc302b85ce3(level, frontier, level_idx, visited, G, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, _frontier_8565, nonempty, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_8578[]
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_b5e61ef8c9d345ed9d85b0a89f2e18d0(level, _frontier_alt_8575, level_idx, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, visited, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
                if _visited_in_dense_8586[]
                    _visited_in_dense_8586 = glam_release!(_visited_in_dense_8586, glam_args)
                    _visited_use_dense_8587 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8587, G, frontier, level, level_idx, visited, ) = kernel_6526b90e78aa42ed8d80b58371ba8b4d(_visited_alt_8583, _frontier_alt_8575, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_in_dense_8578, G, frontier, level, level_idx, visited, _visited_use_dense_8587, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
                else
                    _visited_in_dense_8586 = glam_release!(_visited_in_dense_8586, glam_args)
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, visited, ) = kernel_d5a6bbb34ba74938b619cf9a568be851(visited, _frontier_alt_8575, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
                    _visited_stored_8588 = glam_dimension_size(visited, 1)
                    _visited_use_dense_8587 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8587, G, frontier, level, level_idx, visited, ) = kernel_094a22a8b7054e65967efdc7d8856b0e(_visited_stored_8588, visited, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, _visited_use_dense_8587)
                    _visited_stored_8588 = glam_release!(_visited_stored_8588, glam_args)
                    if _visited_use_dense_8587[]
                        _visited_alt_8583 = glam_release!(_visited_alt_8583, glam_args)
                        _visited_alt_8583 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8587, G, frontier, level, level_idx, visited, ) = kernel_bd6fd6ccbe19463ba6e3b9099831bd9a(visited, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_use_dense_8587, G, frontier, level, level_idx, _visited_alt_8583, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
                _visited_in_dense_8586 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, _visited_use_dense_8587, G, frontier, level, level_idx, visited, ) = kernel_acaa8bbfaaec45c3aef98e7125d42c14(_visited_use_dense_8587, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, visited, _visited_in_dense_8586)
                if _visited_use_dense_8587[]
                    _visited_use_dense_8587 = glam_release!(_visited_use_dense_8587, glam_args)
                    if __frontier_8565_in_dense_8594[]
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                        __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8575, 0), finch_size(G, 1), ))
                        __frontier_8565_nnz_8597 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8565_use_dense_8595 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8565_to_sparse_8596 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_to_sparse_8596, __frontier_8565_use_dense_8595, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_75c958036730433083f9ae5dcf425eba(_frontier_alt_8575, G, _visited_alt_8583, _frontier_8565, _frontier_in_dense_8578, _visited_in_dense_8586, frontier, level, level_idx, visited, __frontier_8565_alt_8591, __frontier_8565_nnz_8597, __frontier_8565_use_dense_8595, __frontier_8565_to_sparse_8596, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1), finch_size(G, 1), finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        __frontier_8565_nnz_8597 = glam_release!(__frontier_8565_nnz_8597, glam_args)
                        if __frontier_8565_to_sparse_8596[]
                            __frontier_8565_to_sparse_8596 = glam_release!(__frontier_8565_to_sparse_8596, glam_args)
                            _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                            _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8595, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_f94dea5b37ef4f92881e8daa4a21d90b(__frontier_8565_alt_8591, __frontier_8565_use_dense_8595, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_8565, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        else
                            __frontier_8565_to_sparse_8596 = glam_release!(__frontier_8565_to_sparse_8596, glam_args)
                        end
                    else
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                        _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8575, 0), finch_size(G, 1), ))
                        (__frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_caff0ea613c94585a96afbbc86f71200(_frontier_alt_8575, G, _visited_alt_8583, __frontier_8565_alt_8591, _frontier_in_dense_8578, _visited_in_dense_8586, frontier, level, level_idx, visited, _frontier_8565, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1), finch_size(G, 1))
                        __frontier_8565_stored_8598 = glam_dimension_size(_frontier_8565, 1)
                        __frontier_8565_use_dense_8595 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_use_dense_8595, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_c19e03e4bce74eabb9541065baea98a7(__frontier_8565_stored_8598, _frontier_8565, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_use_dense_8595)
                        __frontier_8565_stored_8598 = glam_release!(__frontier_8565_stored_8598, glam_args)
                        if __frontier_8565_use_dense_8595[]
                            __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                            __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8595, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ab2533d664bd4c09b112a92a5f218f27(_frontier_8565, __frontier_8565_use_dense_8595, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_alt_8591, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                        end
                    end
                    __frontier_8565_in_dense_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_9527b16228614d688d322663b31e8b16(__frontier_8565_use_dense_8595, __frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_in_dense_8594)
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
                        (__frontier_8565_alt_8591, __frontier_8565_to_sparse_8600, __frontier_8565_use_dense_8599, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_818817d3b903452bb57f21d5852c5130(_frontier_alt_8575, G, visited, _frontier_8565, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, frontier, level, level_idx, __frontier_8565_alt_8591, __frontier_8565_nnz_8601, __frontier_8565_use_dense_8599, __frontier_8565_to_sparse_8600, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1), finch_size(G, 1), finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        __frontier_8565_nnz_8601 = glam_release!(__frontier_8565_nnz_8601, glam_args)
                        if __frontier_8565_to_sparse_8600[]
                            __frontier_8565_to_sparse_8600 = glam_release!(__frontier_8565_to_sparse_8600, glam_args)
                            _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                            _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8599, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_f94dea5b37ef4f92881e8daa4a21d90b(__frontier_8565_alt_8591, __frontier_8565_use_dense_8599, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_8565, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        else
                            __frontier_8565_to_sparse_8600 = glam_release!(__frontier_8565_to_sparse_8600, glam_args)
                        end
                    else
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                        _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8575, 0), finch_size(G, 1), ))
                        (__frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_5fc4296fdade4652a5560666a42d3d81(_frontier_alt_8575, G, visited, __frontier_8565_alt_8591, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, frontier, level, level_idx, _frontier_8565, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1), finch_size(G, 1))
                        __frontier_8565_stored_8602 = glam_dimension_size(_frontier_8565, 1)
                        __frontier_8565_use_dense_8599 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_use_dense_8599, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_c19e03e4bce74eabb9541065baea98a7(__frontier_8565_stored_8602, _frontier_8565, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_use_dense_8599)
                        __frontier_8565_stored_8602 = glam_release!(__frontier_8565_stored_8602, glam_args)
                        if __frontier_8565_use_dense_8599[]
                            __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                            __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8599, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ab2533d664bd4c09b112a92a5f218f27(_frontier_8565, __frontier_8565_use_dense_8599, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_alt_8591, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                        end
                    end
                    __frontier_8565_in_dense_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_9527b16228614d688d322663b31e8b16(__frontier_8565_use_dense_8599, __frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_in_dense_8594)
                    __frontier_8565_use_dense_8599 = glam_release!(__frontier_8565_use_dense_8599, glam_args)
                end
            else
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_c88e14d8497a4833a4dffb1b8b8297b4(level, frontier, level_idx, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, visited, finch_size(frontier, 0), finch_size(frontier, 1))
                if _visited_in_dense_8586[]
                    _visited_in_dense_8586 = glam_release!(_visited_in_dense_8586, glam_args)
                    _visited_use_dense_8589 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8589, G, frontier, level, level_idx, visited, ) = kernel_cebf710ee4ca4a3babf2ac1b191a6663(_visited_alt_8583, frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, G, level, level_idx, visited, _visited_use_dense_8589, finch_size(frontier, 0), finch_size(frontier, 1))
                else
                    _visited_in_dense_8586 = glam_release!(_visited_in_dense_8586, glam_args)
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, visited, ) = kernel_7ed306b2a9044c808c06184a93df20a7(visited, frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, level, level_idx, finch_size(frontier, 0), finch_size(frontier, 1))
                    _visited_stored_8590 = glam_dimension_size(visited, 1)
                    _visited_use_dense_8589 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8589, G, frontier, level, level_idx, visited, ) = kernel_094a22a8b7054e65967efdc7d8856b0e(_visited_stored_8590, visited, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, _visited_use_dense_8589)
                    _visited_stored_8590 = glam_release!(_visited_stored_8590, glam_args)
                    if _visited_use_dense_8589[]
                        _visited_alt_8583 = glam_release!(_visited_alt_8583, glam_args)
                        _visited_alt_8583 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_use_dense_8589, G, frontier, level, level_idx, visited, ) = kernel_bd6fd6ccbe19463ba6e3b9099831bd9a(visited, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_use_dense_8589, G, frontier, level, level_idx, _visited_alt_8583, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
                _visited_in_dense_8586 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, _visited_use_dense_8589, G, frontier, level, level_idx, visited, ) = kernel_acaa8bbfaaec45c3aef98e7125d42c14(_visited_use_dense_8589, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, G, frontier, level, level_idx, visited, _visited_in_dense_8586)
                if _visited_use_dense_8589[]
                    _visited_use_dense_8589 = glam_release!(_visited_use_dense_8589, glam_args)
                    if __frontier_8565_in_dense_8594[]
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                        __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                        __frontier_8565_nnz_8605 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8565_use_dense_8603 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8565_to_sparse_8604 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_to_sparse_8604, __frontier_8565_use_dense_8603, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_eb5c9dd7f9734d50ab30c0aa07cef565(frontier, G, _visited_alt_8583, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_in_dense_8586, level, level_idx, visited, __frontier_8565_alt_8591, __frontier_8565_nnz_8605, __frontier_8565_use_dense_8603, __frontier_8565_to_sparse_8604, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        __frontier_8565_nnz_8605 = glam_release!(__frontier_8565_nnz_8605, glam_args)
                        if __frontier_8565_to_sparse_8604[]
                            __frontier_8565_to_sparse_8604 = glam_release!(__frontier_8565_to_sparse_8604, glam_args)
                            _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                            _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8603, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_f94dea5b37ef4f92881e8daa4a21d90b(__frontier_8565_alt_8591, __frontier_8565_use_dense_8603, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_8565, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        else
                            __frontier_8565_to_sparse_8604 = glam_release!(__frontier_8565_to_sparse_8604, glam_args)
                        end
                    else
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                        _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_70543011bf1841ca8c0ff2d361c61579(frontier, G, _visited_alt_8583, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_in_dense_8586, level, level_idx, visited, _frontier_8565, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_8565_stored_8606 = glam_dimension_size(_frontier_8565, 1)
                        __frontier_8565_use_dense_8603 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_use_dense_8603, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_c19e03e4bce74eabb9541065baea98a7(__frontier_8565_stored_8606, _frontier_8565, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_use_dense_8603)
                        __frontier_8565_stored_8606 = glam_release!(__frontier_8565_stored_8606, glam_args)
                        if __frontier_8565_use_dense_8603[]
                            __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                            __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8603, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ab2533d664bd4c09b112a92a5f218f27(_frontier_8565, __frontier_8565_use_dense_8603, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_alt_8591, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                        end
                    end
                    __frontier_8565_in_dense_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_9527b16228614d688d322663b31e8b16(__frontier_8565_use_dense_8603, __frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_in_dense_8594)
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
                        (__frontier_8565_alt_8591, __frontier_8565_to_sparse_8608, __frontier_8565_use_dense_8607, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ea28ec43a337441b8e5e41875e307f3f(frontier, G, visited, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, level, level_idx, __frontier_8565_alt_8591, __frontier_8565_nnz_8609, __frontier_8565_use_dense_8607, __frontier_8565_to_sparse_8608, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        __frontier_8565_nnz_8609 = glam_release!(__frontier_8565_nnz_8609, glam_args)
                        if __frontier_8565_to_sparse_8608[]
                            __frontier_8565_to_sparse_8608 = glam_release!(__frontier_8565_to_sparse_8608, glam_args)
                            _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                            _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8607, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_f94dea5b37ef4f92881e8daa4a21d90b(__frontier_8565_alt_8591, __frontier_8565_use_dense_8607, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_8565, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                        else
                            __frontier_8565_to_sparse_8608 = glam_release!(__frontier_8565_to_sparse_8608, glam_args)
                        end
                    else
                        __frontier_8565_in_dense_8594 = glam_release!(__frontier_8565_in_dense_8594, glam_args)
                        _frontier_8565 = glam_release!(_frontier_8565, glam_args)
                        _frontier_8565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_3a53661b4a68469482afde0f856adc49(frontier, G, visited, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, level, level_idx, _frontier_8565, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_8565_stored_8610 = glam_dimension_size(_frontier_8565, 1)
                        __frontier_8565_use_dense_8607 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_8565_alt_8591, __frontier_8565_use_dense_8607, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_c19e03e4bce74eabb9541065baea98a7(__frontier_8565_stored_8610, _frontier_8565, __frontier_8565_alt_8591, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_use_dense_8607)
                        __frontier_8565_stored_8610 = glam_release!(__frontier_8565_stored_8610, glam_args)
                        if __frontier_8565_use_dense_8607[]
                            __frontier_8565_alt_8591 = glam_release!(__frontier_8565_alt_8591, glam_args)
                            __frontier_8565_alt_8591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                            (__frontier_8565_alt_8591, __frontier_8565_use_dense_8607, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ab2533d664bd4c09b112a92a5f218f27(_frontier_8565, __frontier_8565_use_dense_8607, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_alt_8591, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                        end
                    end
                    __frontier_8565_in_dense_8594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_9527b16228614d688d322663b31e8b16(__frontier_8565_use_dense_8607, __frontier_8565_alt_8591, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, __frontier_8565_in_dense_8594)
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
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_to_sparse_8580, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_91069584a9a24d78b1db02390b917016(__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_alt_8575, _frontier_nnz_8581, _frontier_use_dense_8579, _frontier_to_sparse_8580, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                    _frontier_nnz_8581 = glam_release!(_frontier_nnz_8581, glam_args)
                    if _frontier_to_sparse_8580[]
                        _frontier_to_sparse_8580 = glam_release!(_frontier_to_sparse_8580, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_5a7bf03719364183b0309df8fab74a2b(__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, frontier, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                    else
                        _frontier_to_sparse_8580 = glam_release!(_frontier_to_sparse_8580, glam_args)
                    end
                else
                    _frontier_in_dense_8578 = glam_release!(_frontier_in_dense_8578, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1), ))
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ac70fba1c696402dae07a797d29de28e(__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, frontier, finch_size(__frontier_8565_alt_8591, 0), finch_size(__frontier_8565_alt_8591, 1))
                    _frontier_stored_8582 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_8579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_280a4ab805a24a77bb0eb264a3ee0b62(_frontier_stored_8582, frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, _frontier_use_dense_8579)
                    _frontier_stored_8582 = glam_release!(_frontier_stored_8582, glam_args)
                    if _frontier_use_dense_8579[]
                        _frontier_alt_8575 = glam_release!(_frontier_alt_8575, glam_args)
                        _frontier_alt_8575 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(frontier, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_ae11732c0ffd4e4cb6f3e8fde50165ad(frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, _frontier_alt_8575, finch_size(frontier, 0), finch_size(frontier, 1))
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
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_to_sparse_8580, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_490bd156c2b04a3b979c26ed1b6d1e08(_frontier_8565, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_alt_8575, _frontier_nnz_8581, _frontier_use_dense_8579, _frontier_to_sparse_8580, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
                    _frontier_nnz_8581 = glam_release!(_frontier_nnz_8581, glam_args)
                    if _frontier_to_sparse_8580[]
                        _frontier_to_sparse_8580 = glam_release!(_frontier_to_sparse_8580, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_1257d5f40e9e4a1e96e9fb93dc594d9a(_frontier_alt_8575, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, frontier, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
                    else
                        _frontier_to_sparse_8580 = glam_release!(_frontier_to_sparse_8580, glam_args)
                    end
                else
                    _frontier_in_dense_8578 = glam_release!(_frontier_in_dense_8578, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_624335bca07341c091560d94f342c380(_frontier_8565, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, frontier, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                    _frontier_stored_8582 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_8579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_280a4ab805a24a77bb0eb264a3ee0b62(_frontier_stored_8582, frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, _frontier_use_dense_8579)
                    _frontier_stored_8582 = glam_release!(_frontier_stored_8582, glam_args)
                    if _frontier_use_dense_8579[]
                        _frontier_alt_8575 = glam_release!(_frontier_alt_8575, glam_args)
                        _frontier_alt_8575 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1), ))
                        (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_2f06b7ab2a144552847698c68f1a98e1(_frontier_8565, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, _frontier_alt_8575, finch_size(_frontier_8565, 0), finch_size(_frontier_8565, 1))
                    end
                end
            end
            _frontier_in_dense_8578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _frontier_use_dense_8579, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, ) = kernel_820c5cda959d42a194f31b85e4c97f52(_frontier_use_dense_8579, level_idx, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, visited, _frontier_in_dense_8578)
            if _frontier_use_dense_8579[]
                _frontier_use_dense_8579 = glam_release!(_frontier_use_dense_8579, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, ) = kernel_691b0fcdeab441b9b02448ee83b307e1(_frontier_alt_8575, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_8575, 0), finch_size(_frontier_alt_8575, 1))
            else
                _frontier_use_dense_8579 = glam_release!(_frontier_use_dense_8579, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, frontier, level, level_idx, nonempty, visited, ) = kernel_07e4630b496e4304a45d2ea5fe05094f(frontier, __frontier_8565_alt_8591, __frontier_8565_in_dense_8594, _frontier_8565, _frontier_alt_8575, _frontier_in_dense_8578, _visited_alt_8583, _visited_in_dense_8586, G, level, level_idx, visited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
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
