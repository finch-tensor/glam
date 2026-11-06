module Glam_bfs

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_fb5214b3644a49f18e2a4a9f6fb52c5c(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#2 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_0f4114198a264d7ebe9998858c06a943(v0,v1,v2,v3)
        v0[identity(v1[] + 1)] := true
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v2,v0
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#3 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#3, G, frontier, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_6eeda4cf09c64299b6bbac983ed6fc74(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v0,v1,v2
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#4 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#4, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = 1
    Finch.@finch_kernel function kernel_37fe12e6853846b88967c40bb3a031d6(v0,v1,v2,v3,v4,v5,v6,v7)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 1
        v5 .= false
        for v12 = 1:v7
            v5[] |= v0[v12]
        end
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v6,v1,v0,v2,v4,v5,v3
    end
end)

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #init_arg#7 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#0, #init_arg#7, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_4e15661bc9ee48b4928b31f3f2ea4b06(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v7,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 5
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#14 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #init_arg#14, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_8038051e668b44bb9a336bbb179a39b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= false
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v8,v9,v3,v4,v5,v6,v7,v0
    end
end)

# block kernel 6
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#21 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#6, #frontier_in_dense#8, #init_arg#21, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_c0c953efa5854b74908efa90620eaf9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= false
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v11,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 7
# arguments: ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3c934060c6564f32b3b4ca3d9d226143(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= false
        return v0,v11,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_7721644e310247838c63970708e6c40a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v21)
        for v22 = 1:v14
            v0[v22] |= (v1[v22] * v2[])
        end
        for v23 = 1:v14
            if !isequal(v1[v23],false)
                v3[v23] |= v1[v23]
            end
        end
        v11 .= false
        for v24 = 1:v14
            if !isequal(v1[v24],false)
                for v25 = 1:v17
                    if !isequal(Finch.and(Finch.and(v1[v24],v4[v25,v24]),!(v3[Finch.follow(v25)])),false)
                        v11[v25] |= Finch.and(Finch.and(v1[v24],v4[v25,v24]),!(v3[Finch.follow(v25)]))
                    end
                end
            end
        end
        v1 .= false
        for v26 = 1:v21
            if !isequal(v11[v26],false)
                v1[v26] <<Finch.initwrite(false)>>= v11[v26]
            end
        end
        v2[] += 1
        v12 .= false
        for v27 = 1:v21
            v12[] |= v11[v27]
        end
        return v5,v6,v11,v7,v8,v9,v10,v4,v1,v0,v2,v12,v3
    end
end)

# block kernel 9
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_66b1a04c72fb49d2a3e66611ee2b7f38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v21 = 1:v13
            v0[v21] |= (v1[v21] * v2[])
        end
        return v3,v4,v5,v1,v6,v7,v8,v9,v10,v0,v2,v11
    end
end)

# block kernel 10
# arguments: #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_use_dense#16, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
    Finch.@finch_kernel function kernel_bcbe871ef223486c9a625f13443730c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v21 = 1:v13
            v0[v21] |= v1[v21]
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= true
        return v2,v3,v4,v1,v5,v0,v11,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
    Finch.@finch_kernel function kernel_c0958cc3761b4a628c7c6849d7b1dd71(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        for v20 = 1:v12
            if !isequal(v1[v20],false)
                v0[v20] |= v1[v20]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v0
    end
end)

# block kernel 12
# arguments: #visited_stored#17 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_use_dense#16, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6109bf55582a4d37adab7b057cafae37(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v12,v8,v9,v10,v11,v1
    end
end)

# block kernel 13
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_use_dense#16, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_3b678b239dc64ecc85620f657b60ecb2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= v0[v21]
        end
        return v1,v2,v3,v4,v5,v11,v6,v7,v8,v9,v10,v0
    end
end)

# block kernel 14
# arguments: #visited_use_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, #visited_use_dense#16, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_016b94624e2b4a11bebf332318843e36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v12,v0,v7,v8,v9,v10,v11
    end
end)

# block kernel 15
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_nnz#25 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_use_dense#23 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#24 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_to_sparse#24, ##frontier#0_use_dense#23, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_6f44ed13e9054e40b525e09bace53231(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
        v10 .= false
        for v23 = 1:v14
            if !isequal(v0[v23],false)
                for v24 = 1:v16
                    v10[v24] |= Finch.and(Finch.and(v0[v23],v1[v24,v23]),!(v2[v24]))
                end
            end
        end
        v11 .= 0
        for v25 = 1:v22
            v11[] += !isequal(v10[v25],false)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 16
# arguments: ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#23 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#23, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_e6e491fe41474326bfc85ba685161230(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            if !isequal(v0[v21],false)
                v11[v21] <<Finch.initwrite(false)>>= v0[v21]
            end
        end
        return v0,v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 17
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_7fbcb7c860f8434d9dc306b3929dca52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    if !isequal(Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[v21])),false)
                        v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[v21]))
                    end
                end
            end
        end
        return v3,v10,v0,v4,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 18
# arguments: ##frontier#0_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#23 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#23, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1c2ff957ed6b491db589fd16f7653eb4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v12,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 19
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#23 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#23, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_af46bc2120a24824b4a3f29e4cec7eb9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= v0[v21]
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 20
# arguments: ##frontier#0_use_dense#23 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_41d35b0d3e63444b8754b90c916ba484(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 21
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_nnz#29 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_use_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#28 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_to_sparse#28, ##frontier#0_use_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_ceabe46dc7324fd789bc37c4e0038e22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
        v10 .= false
        for v23 = 1:v14
            if !isequal(v0[v23],false)
                for v24 = 1:v16
                    v10[v24] |= Finch.and(Finch.and(v0[v23],v1[v24,v23]),!(v2[Finch.follow(v24)]))
                end
            end
        end
        v11 .= 0
        for v25 = 1:v22
            v11[] += !isequal(v10[v25],false)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 22
# arguments: ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_e6e491fe41474326bfc85ba685161230

# block kernel 23
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_b9bbfe2a3c8a40f4811d3f0301d191ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    if !isequal(Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[Finch.follow(v21)])),false)
                        v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[Finch.follow(v21)]))
                    end
                end
            end
        end
        return v3,v10,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 24
# arguments: ##frontier#0_stored#30 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_1c2ff957ed6b491db589fd16f7653eb4

# block kernel 25
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_af46bc2120a24824b4a3f29e4cec7eb9

# block kernel 26
# arguments: ##frontier#0_use_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_41d35b0d3e63444b8754b90c916ba484

# block kernel 27
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_9d7f6867c2c24a8e97ed854a249449d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v21 = 1:v13
            v0[v21] |= (v1[v21] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v0,v2,v11
    end
end)

# block kernel 28
# arguments: #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_use_dense#18, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
    Finch.@finch_kernel function kernel_5bcce3e4926046b890244b6e35269b57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v21 = 1:v13
            v0[v21] |= v1[v21]
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= true
        return v2,v3,v4,v5,v6,v0,v11,v7,v1,v8,v9,v10
    end
end)

# block kernel 29
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
    Finch.@finch_kernel function kernel_e4abe9029cc945f6b48564aea83a8e5c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        for v20 = 1:v12
            if !isequal(v1[v20],false)
                v0[v20] |= v1[v20]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v0
    end
end)

# block kernel 30
# arguments: #visited_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_use_dense#18, G, frontier, level, level_idx, visited
# reuses kernel_6109bf55582a4d37adab7b057cafae37

# block kernel 31
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_use_dense#18, G, frontier, level, level_idx, visited
# reuses kernel_3b678b239dc64ecc85620f657b60ecb2

# block kernel 32
# arguments: #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, #visited_use_dense#18, G, frontier, level, level_idx, visited
# reuses kernel_016b94624e2b4a11bebf332318843e36

# block kernel 33
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_nnz#33 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_use_dense#31 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#32 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_to_sparse#32, ##frontier#0_use_dense#31, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_f0718a95d2164d23a28c9dc77c50c44d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
        v10 .= false
        for v23 = 1:v14
            if !isequal(v0[v23],false)
                for v24 = 1:v16
                    v10[v24] |= Finch.and(Finch.and(v0[v23],v1[v24,v23]),!(v2[v24]))
                end
            end
        end
        v11 .= 0
        for v25 = 1:v22
            v11[] += !isequal(v10[v25],false)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 34
# arguments: ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#31 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#31, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_e6e491fe41474326bfc85ba685161230

# block kernel 35
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_8adbf95f187e46bfa929dccc3f5cacbb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    if !isequal(Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[v21])),false)
                        v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[v21]))
                    end
                end
            end
        end
        return v3,v10,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 36
# arguments: ##frontier#0_stored#34 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#31 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#31, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_1c2ff957ed6b491db589fd16f7653eb4

# block kernel 37
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#31 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#31, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_af46bc2120a24824b4a3f29e4cec7eb9

# block kernel 38
# arguments: ##frontier#0_use_dense#31 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_41d35b0d3e63444b8754b90c916ba484

# block kernel 39
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_nnz#37 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_use_dense#35 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#36 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_to_sparse#36, ##frontier#0_use_dense#35, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_858651530d794123860f9570dc6fa106(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
        v10 .= false
        for v23 = 1:v14
            if !isequal(v0[v23],false)
                for v24 = 1:v16
                    v10[v24] |= Finch.and(Finch.and(v0[v23],v1[v24,v23]),!(v2[Finch.follow(v24)]))
                end
            end
        end
        v11 .= 0
        for v25 = 1:v22
            v11[] += !isequal(v10[v25],false)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 40
# arguments: ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#35 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#35, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_e6e491fe41474326bfc85ba685161230

# block kernel 41
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_cdf0c5b0b9a645da84d8a4b96cd828fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    if !isequal(Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[Finch.follow(v21)])),false)
                        v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[Finch.follow(v21)]))
                    end
                end
            end
        end
        return v3,v10,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 42
# arguments: ##frontier#0_stored#38 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#35 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#35, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_1c2ff957ed6b491db589fd16f7653eb4

# block kernel 43
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#35 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#35, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_af46bc2120a24824b4a3f29e4cec7eb9

# block kernel 44
# arguments: ##frontier#0_use_dense#35 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_41d35b0d3e63444b8754b90c916ba484

# block kernel 45
# arguments: ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#11 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#10 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_to_sparse#10, #frontier_use_dense#9, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
    Finch.@finch_kernel function kernel_da0f25cd20e24de6b2a1ed7ce8024cee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v10 .= false
        for v23 = 1:v14
            v10[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        v11 .= 0
        for v24 = 1:v14
            v11[] += !isequal(v0[v24],false)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v1,v2,v10,v13,v12,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 46
# arguments: ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_b3c6f8fe98f2464195ba08afbd7de61b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            if !isequal(v0[v21],false)
                v11[v21] <<Finch.initwrite(false)>>= v0[v21]
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 47
# arguments: ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_9f4f77687b27429495bba40dea96016b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                v10[v20] <<Finch.initwrite(false)>>= v0[v20]
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 48
# arguments: #frontier_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_651f38b1adf84b5a845ae7afc06ca9cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v12,v6,v7,v8,v1,v9,v10,v11
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_760c3222b40e47368426fc8cbc20a3e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= v0[v21]
        end
        return v1,v2,v3,v11,v4,v5,v6,v7,v0,v8,v9,v10
    end
end)

# block kernel 50
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#11 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#10 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_to_sparse#10, #frontier_use_dense#9, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_9429611bbaf343648b62d368355ddaa8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v22)
        v10 .= false
        for v23 = 1:v14
            v10[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        v11 .= 0
        for v24 = 1:v22
            v11[] += !isequal(v10[v24],false)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v1,v2,v0,v10,v13,v12,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 51
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_1968ac827c9a4668a7d981eb922822f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            if !isequal(v0[v21],false)
                v11[v21] <<Finch.initwrite(false)>>= v0[v21]
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 52
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_ad470d8838fb4ff6b98b82b7babd6e23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                v10[v20] <<Finch.initwrite(false)>>= v0[v20]
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 53
# arguments: #frontier_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_651f38b1adf84b5a845ae7afc06ca9cd

# block kernel 54
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_c0641c854c164d24ab5c21387fe3d0bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= v0[v21]
        end
        return v1,v2,v0,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 55
# arguments: #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #frontier_use_dense#9, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_76a4c1a2f51d41aa8a761d54691c062a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v12,v0,v6,v7,v8,v9,v10,v1,v11
    end
end)

# block kernel 56
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
    Finch.@finch_kernel function kernel_8ed2c84bb22a404fb775d007f9f17be9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v22 = 1:v13
            v12[] |= v0[v22]
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v12,v11
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
    Finch.@finch_kernel function kernel_49ff2210fc414b718596d76a9bc2457f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v22 = 1:v13
            v12[] |= v0[v22]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v12,v11
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))

function bfs(G, source)
    local _init_arg_1, frontier, _init_arg_2, level, _init_arg_3, visited, level_idx, nonempty, _init_arg_4, _frontier_0, _init_arg_7, _frontier_alt_6, _frontier_in_dense_8, _init_arg_14, _visited_alt_13, _visited_in_dense_15, _init_arg_21, __frontier_0_alt_20, __frontier_0_in_dense_22, _visited_use_dense_16, _visited_stored_17, __frontier_0_nnz_25, __frontier_0_use_dense_23, __frontier_0_to_sparse_24, __frontier_0_stored_26, __frontier_0_nnz_29, __frontier_0_use_dense_27, __frontier_0_to_sparse_28, __frontier_0_stored_30, _visited_use_dense_18, _visited_stored_19, __frontier_0_nnz_33, __frontier_0_use_dense_31, __frontier_0_to_sparse_32, __frontier_0_stored_34, __frontier_0_nnz_37, __frontier_0_use_dense_35, __frontier_0_to_sparse_36, __frontier_0_stored_38, _frontier_nnz_11, _frontier_use_dense_9, _frontier_to_sparse_10, _frontier_stored_12
    glam_args = (G, source, )
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, G, source, ) = kernel_fb5214b3644a49f18e2a4a9f6fb52c5c(G, source, _init_arg_1)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1[]))), Int(_init_arg_1[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    _init_arg_2 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2, G, frontier, ) = kernel_0f4114198a264d7ebe9998858c06a943(frontier, source, G, _init_arg_2)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_2[]))), Int(_init_arg_2[])))
    _init_arg_2 = glam_release!(_init_arg_2, glam_args)
    _init_arg_3 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_3, G, frontier, level, ) = kernel_6eeda4cf09c64299b6bbac983ed6fc74(G, frontier, level, _init_arg_3)
    visited = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_3[]))), Int(_init_arg_3[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_3[])), Finch.PlusOneVector(Int64[])))
    _init_arg_3 = glam_release!(_init_arg_3, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4, G, frontier, level, level_idx, nonempty, visited, ) = kernel_37fe12e6853846b88967c40bb3a031d6(frontier, G, level, visited, level_idx, nonempty, _init_arg_4, finch_size(frontier, 0))
    _frontier_0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_4[]))), Int(_init_arg_4[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_4[])), Finch.PlusOneVector(Int64[])))
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    _init_arg_7 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _init_arg_7, G, frontier, level, level_idx, nonempty, visited, ) = kernel_4e15661bc9ee48b4928b31f3f2ea4b06(frontier, _frontier_0, G, level, level_idx, nonempty, visited, _init_arg_7)
    _frontier_alt_6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_7[]))), Int(_init_arg_7[])))
    _init_arg_7 = glam_release!(_init_arg_7, glam_args)
    _frontier_in_dense_8 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_14 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _frontier_alt_6, _frontier_in_dense_8, _init_arg_14, G, frontier, level, level_idx, nonempty, visited, ) = kernel_8038051e668b44bb9a336bbb179a39b8(visited, _frontier_0, _frontier_alt_6, G, frontier, level, level_idx, nonempty, _frontier_in_dense_8, _init_arg_14)
    _visited_alt_13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_14[]))), Int(_init_arg_14[])))
    _init_arg_14 = glam_release!(_init_arg_14, glam_args)
    _visited_in_dense_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_21 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_6, _frontier_in_dense_8, _init_arg_21, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, ) = kernel_c0c953efa5854b74908efa90620eaf9a(_frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_15, _init_arg_21)
    _frontier_0 = glam_release!(_frontier_0, glam_args)
    __frontier_0_alt_20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_21[]))), Int(_init_arg_21[])))
    _init_arg_21 = glam_release!(_init_arg_21, glam_args)
    __frontier_0_in_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, ) = kernel_3c934060c6564f32b3b4ca3d9d226143(__frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, __frontier_0_in_dense_22)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
        nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, ) = kernel_7721644e310247838c63970708e6c40a(level, frontier, level_idx, visited, G, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, _frontier_0, nonempty, finch_size(frontier, 0), finch_size(G, 1), finch_size(_frontier_0, 0))
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_8[]
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_66b1a04c72fb49d2a3e66611ee2b7f38(level, _frontier_alt_6, level_idx, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, visited, finch_size(_frontier_alt_6, 0))
                if _visited_in_dense_15[]
                    _visited_in_dense_15 = glam_release!(_visited_in_dense_15, glam_args)
                    _visited_use_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_16, G, frontier, level, level_idx, visited, ) = kernel_bcbe871ef223486c9a625f13443730c2(_visited_alt_13, _frontier_alt_6, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_in_dense_8, G, frontier, level, level_idx, visited, _visited_use_dense_16, finch_size(_frontier_alt_6, 0))
                else
                    _visited_in_dense_15 = glam_release!(_visited_in_dense_15, glam_args)
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, visited, ) = kernel_c0958cc3761b4a628c7c6849d7b1dd71(visited, _frontier_alt_6, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, finch_size(_frontier_alt_6, 0))
                    _visited_stored_17 = glam_dimension_size(visited, 0)
                    _visited_use_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_16, G, frontier, level, level_idx, visited, ) = kernel_6109bf55582a4d37adab7b057cafae37(_visited_stored_17, visited, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, _visited_use_dense_16)
                    _visited_stored_17 = glam_release!(_visited_stored_17, glam_args)
                    if _visited_use_dense_16[]
                        _visited_alt_13 = glam_release!(_visited_alt_13, glam_args)
                        _visited_alt_13 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_16, G, frontier, level, level_idx, visited, ) = kernel_3b678b239dc64ecc85620f657b60ecb2(visited, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_use_dense_16, G, frontier, level, level_idx, _visited_alt_13, finch_size(visited, 0))
                    end
                end
                _visited_in_dense_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, _visited_use_dense_16, G, frontier, level, level_idx, visited, ) = kernel_016b94624e2b4a11bebf332318843e36(_visited_use_dense_16, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, visited, _visited_in_dense_15)
                if _visited_use_dense_16[]
                    _visited_use_dense_16 = glam_release!(_visited_use_dense_16, glam_args)
                    if __frontier_0_in_dense_22[]
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                        __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        __frontier_0_nnz_25 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_0_use_dense_23 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_0_to_sparse_24 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_to_sparse_24, __frontier_0_use_dense_23, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_6f44ed13e9054e40b525e09bace53231(_frontier_alt_6, G, _visited_alt_13, _frontier_0, _frontier_in_dense_8, _visited_in_dense_15, frontier, level, level_idx, visited, __frontier_0_alt_20, __frontier_0_nnz_25, __frontier_0_use_dense_23, __frontier_0_to_sparse_24, finch_size(_frontier_alt_6, 0), finch_size(G, 1), finch_size(__frontier_0_alt_20, 0))
                        __frontier_0_nnz_25 = glam_release!(__frontier_0_nnz_25, glam_args)
                        if __frontier_0_to_sparse_24[]
                            __frontier_0_to_sparse_24 = glam_release!(__frontier_0_to_sparse_24, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_23, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_e6e491fe41474326bfc85ba685161230(__frontier_0_alt_20, __frontier_0_use_dense_23, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_0, finch_size(__frontier_0_alt_20, 0))
                        else
                            __frontier_0_to_sparse_24 = glam_release!(__frontier_0_to_sparse_24, glam_args)
                        end
                    else
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_7fbcb7c860f8434d9dc306b3929dca52(_frontier_alt_6, G, _visited_alt_13, __frontier_0_alt_20, _frontier_in_dense_8, _visited_in_dense_15, frontier, level, level_idx, visited, _frontier_0, finch_size(_frontier_alt_6, 0), finch_size(G, 1))
                        __frontier_0_stored_26 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_23 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_use_dense_23, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_1c2ff957ed6b491db589fd16f7653eb4(__frontier_0_stored_26, _frontier_0, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_use_dense_23)
                        __frontier_0_stored_26 = glam_release!(__frontier_0_stored_26, glam_args)
                        if __frontier_0_use_dense_23[]
                            __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                            __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_23, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_af46bc2120a24824b4a3f29e4cec7eb9(_frontier_0, __frontier_0_use_dense_23, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_alt_20, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_41d35b0d3e63444b8754b90c916ba484(__frontier_0_use_dense_23, __frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_in_dense_22)
                    __frontier_0_use_dense_23 = glam_release!(__frontier_0_use_dense_23, glam_args)
                else
                    _visited_use_dense_16 = glam_release!(_visited_use_dense_16, glam_args)
                    if __frontier_0_in_dense_22[]
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                        __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        __frontier_0_nnz_29 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_0_use_dense_27 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_0_to_sparse_28 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_to_sparse_28, __frontier_0_use_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_ceabe46dc7324fd789bc37c4e0038e22(_frontier_alt_6, G, visited, _frontier_0, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, frontier, level, level_idx, __frontier_0_alt_20, __frontier_0_nnz_29, __frontier_0_use_dense_27, __frontier_0_to_sparse_28, finch_size(_frontier_alt_6, 0), finch_size(G, 1), finch_size(__frontier_0_alt_20, 0))
                        __frontier_0_nnz_29 = glam_release!(__frontier_0_nnz_29, glam_args)
                        if __frontier_0_to_sparse_28[]
                            __frontier_0_to_sparse_28 = glam_release!(__frontier_0_to_sparse_28, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_e6e491fe41474326bfc85ba685161230(__frontier_0_alt_20, __frontier_0_use_dense_27, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_0, finch_size(__frontier_0_alt_20, 0))
                        else
                            __frontier_0_to_sparse_28 = glam_release!(__frontier_0_to_sparse_28, glam_args)
                        end
                    else
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_b9bbfe2a3c8a40f4811d3f0301d191ac(_frontier_alt_6, G, visited, __frontier_0_alt_20, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, frontier, level, level_idx, _frontier_0, finch_size(_frontier_alt_6, 0), finch_size(G, 1))
                        __frontier_0_stored_30 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_27 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_use_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_1c2ff957ed6b491db589fd16f7653eb4(__frontier_0_stored_30, _frontier_0, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_use_dense_27)
                        __frontier_0_stored_30 = glam_release!(__frontier_0_stored_30, glam_args)
                        if __frontier_0_use_dense_27[]
                            __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                            __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_af46bc2120a24824b4a3f29e4cec7eb9(_frontier_0, __frontier_0_use_dense_27, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_alt_20, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_41d35b0d3e63444b8754b90c916ba484(__frontier_0_use_dense_27, __frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_in_dense_22)
                    __frontier_0_use_dense_27 = glam_release!(__frontier_0_use_dense_27, glam_args)
                end
            else
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_9d7f6867c2c24a8e97ed854a249449d9(level, frontier, level_idx, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, visited, finch_size(frontier, 0))
                if _visited_in_dense_15[]
                    _visited_in_dense_15 = glam_release!(_visited_in_dense_15, glam_args)
                    _visited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_5bcce3e4926046b890244b6e35269b57(_visited_alt_13, frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, G, level, level_idx, visited, _visited_use_dense_18, finch_size(frontier, 0))
                else
                    _visited_in_dense_15 = glam_release!(_visited_in_dense_15, glam_args)
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, visited, ) = kernel_e4abe9029cc945f6b48564aea83a8e5c(visited, frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, level, level_idx, finch_size(frontier, 0))
                    _visited_stored_19 = glam_dimension_size(visited, 0)
                    _visited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_6109bf55582a4d37adab7b057cafae37(_visited_stored_19, visited, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, _visited_use_dense_18)
                    _visited_stored_19 = glam_release!(_visited_stored_19, glam_args)
                    if _visited_use_dense_18[]
                        _visited_alt_13 = glam_release!(_visited_alt_13, glam_args)
                        _visited_alt_13 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_3b678b239dc64ecc85620f657b60ecb2(visited, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_use_dense_18, G, frontier, level, level_idx, _visited_alt_13, finch_size(visited, 0))
                    end
                end
                _visited_in_dense_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_016b94624e2b4a11bebf332318843e36(_visited_use_dense_18, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, visited, _visited_in_dense_15)
                if _visited_use_dense_18[]
                    _visited_use_dense_18 = glam_release!(_visited_use_dense_18, glam_args)
                    if __frontier_0_in_dense_22[]
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                        __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        __frontier_0_nnz_33 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_0_use_dense_31 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_0_to_sparse_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_to_sparse_32, __frontier_0_use_dense_31, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_f0718a95d2164d23a28c9dc77c50c44d(frontier, G, _visited_alt_13, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_in_dense_15, level, level_idx, visited, __frontier_0_alt_20, __frontier_0_nnz_33, __frontier_0_use_dense_31, __frontier_0_to_sparse_32, finch_size(frontier, 0), finch_size(G, 1), finch_size(__frontier_0_alt_20, 0))
                        __frontier_0_nnz_33 = glam_release!(__frontier_0_nnz_33, glam_args)
                        if __frontier_0_to_sparse_32[]
                            __frontier_0_to_sparse_32 = glam_release!(__frontier_0_to_sparse_32, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_31, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_e6e491fe41474326bfc85ba685161230(__frontier_0_alt_20, __frontier_0_use_dense_31, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_0, finch_size(__frontier_0_alt_20, 0))
                        else
                            __frontier_0_to_sparse_32 = glam_release!(__frontier_0_to_sparse_32, glam_args)
                        end
                    else
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_8adbf95f187e46bfa929dccc3f5cacbb(frontier, G, _visited_alt_13, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_in_dense_15, level, level_idx, visited, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_0_stored_34 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_31 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_use_dense_31, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_1c2ff957ed6b491db589fd16f7653eb4(__frontier_0_stored_34, _frontier_0, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_use_dense_31)
                        __frontier_0_stored_34 = glam_release!(__frontier_0_stored_34, glam_args)
                        if __frontier_0_use_dense_31[]
                            __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                            __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_31, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_af46bc2120a24824b4a3f29e4cec7eb9(_frontier_0, __frontier_0_use_dense_31, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_alt_20, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_41d35b0d3e63444b8754b90c916ba484(__frontier_0_use_dense_31, __frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_in_dense_22)
                    __frontier_0_use_dense_31 = glam_release!(__frontier_0_use_dense_31, glam_args)
                else
                    _visited_use_dense_18 = glam_release!(_visited_use_dense_18, glam_args)
                    if __frontier_0_in_dense_22[]
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                        __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        __frontier_0_nnz_37 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_0_use_dense_35 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_0_to_sparse_36 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_to_sparse_36, __frontier_0_use_dense_35, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_858651530d794123860f9570dc6fa106(frontier, G, visited, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, level, level_idx, __frontier_0_alt_20, __frontier_0_nnz_37, __frontier_0_use_dense_35, __frontier_0_to_sparse_36, finch_size(frontier, 0), finch_size(G, 1), finch_size(__frontier_0_alt_20, 0))
                        __frontier_0_nnz_37 = glam_release!(__frontier_0_nnz_37, glam_args)
                        if __frontier_0_to_sparse_36[]
                            __frontier_0_to_sparse_36 = glam_release!(__frontier_0_to_sparse_36, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_35, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_e6e491fe41474326bfc85ba685161230(__frontier_0_alt_20, __frontier_0_use_dense_35, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_0, finch_size(__frontier_0_alt_20, 0))
                        else
                            __frontier_0_to_sparse_36 = glam_release!(__frontier_0_to_sparse_36, glam_args)
                        end
                    else
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_cdf0c5b0b9a645da84d8a4b96cd828fc(frontier, G, visited, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, level, level_idx, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_0_stored_38 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_35 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_use_dense_35, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_1c2ff957ed6b491db589fd16f7653eb4(__frontier_0_stored_38, _frontier_0, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_use_dense_35)
                        __frontier_0_stored_38 = glam_release!(__frontier_0_stored_38, glam_args)
                        if __frontier_0_use_dense_35[]
                            __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                            __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_35, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_af46bc2120a24824b4a3f29e4cec7eb9(_frontier_0, __frontier_0_use_dense_35, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_alt_20, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_41d35b0d3e63444b8754b90c916ba484(__frontier_0_use_dense_35, __frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_in_dense_22)
                    __frontier_0_use_dense_35 = glam_release!(__frontier_0_use_dense_35, glam_args)
                end
            end
            if __frontier_0_in_dense_22[]
                if _frontier_in_dense_8[]
                    _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
                    _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
                    _frontier_alt_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_20, 0), ))
                    _frontier_nnz_11 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_9 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _frontier_to_sparse_10 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_to_sparse_10, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_da0f25cd20e24de6b2a1ed7ce8024cee(__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_alt_6, _frontier_nnz_11, _frontier_use_dense_9, _frontier_to_sparse_10, finch_size(__frontier_0_alt_20, 0))
                    _frontier_nnz_11 = glam_release!(_frontier_nnz_11, glam_args)
                    if _frontier_to_sparse_10[]
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_b3c6f8fe98f2464195ba08afbd7de61b(__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, frontier, finch_size(__frontier_0_alt_20, 0))
                    else
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                    end
                else
                    _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_9f4f77687b27429495bba40dea96016b(__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, frontier, finch_size(__frontier_0_alt_20, 0))
                    _frontier_stored_12 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_9 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_651f38b1adf84b5a845ae7afc06ca9cd(_frontier_stored_12, frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, _frontier_use_dense_9)
                    _frontier_stored_12 = glam_release!(_frontier_stored_12, glam_args)
                    if _frontier_use_dense_9[]
                        _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
                        _frontier_alt_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_760c3222b40e47368426fc8cbc20a3e7(frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, _frontier_alt_6, finch_size(frontier, 0))
                    end
                end
            else
                if _frontier_in_dense_8[]
                    _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
                    _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
                    _frontier_alt_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                    _frontier_nnz_11 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_9 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _frontier_to_sparse_10 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_to_sparse_10, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_9429611bbaf343648b62d368355ddaa8(_frontier_0, __frontier_0_alt_20, __frontier_0_in_dense_22, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_alt_6, _frontier_nnz_11, _frontier_use_dense_9, _frontier_to_sparse_10, finch_size(_frontier_0, 0), finch_size(_frontier_alt_6, 0))
                    _frontier_nnz_11 = glam_release!(_frontier_nnz_11, glam_args)
                    if _frontier_to_sparse_10[]
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_alt_6, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_1968ac827c9a4668a7d981eb922822f6(_frontier_alt_6, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, frontier, finch_size(_frontier_alt_6, 0))
                    else
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                    end
                else
                    _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_0, 0), ))
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_ad470d8838fb4ff6b98b82b7babd6e23(_frontier_0, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, frontier, finch_size(_frontier_0, 0))
                    _frontier_stored_12 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_9 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_651f38b1adf84b5a845ae7afc06ca9cd(_frontier_stored_12, frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, _frontier_use_dense_9)
                    _frontier_stored_12 = glam_release!(_frontier_stored_12, glam_args)
                    if _frontier_use_dense_9[]
                        _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
                        _frontier_alt_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_c0641c854c164d24ab5c21387fe3d0bd(_frontier_0, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_alt_6, finch_size(_frontier_0, 0))
                    end
                end
            end
            _frontier_in_dense_8 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_76a4c1a2f51d41aa8a761d54691c062a(_frontier_use_dense_9, level_idx, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, frontier, level, visited, _frontier_in_dense_8)
            if _frontier_use_dense_9[]
                _frontier_use_dense_9 = glam_release!(_frontier_use_dense_9, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, ) = kernel_8ed2c84bb22a404fb775d007f9f17be9(_frontier_alt_6, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_6, 0))
            else
                _frontier_use_dense_9 = glam_release!(_frontier_use_dense_9, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, ) = kernel_49ff2210fc414b718596d76a9bc2457f(frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, nonempty, finch_size(frontier, 0))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
    _frontier_0 = glam_release!(_frontier_0, glam_args)
    _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
    _visited_alt_13 = glam_release!(_visited_alt_13, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    visited = glam_release!(visited, glam_args)
    if _frontier_in_dense_8[]
        _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
    else
        _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
    end
    if _visited_in_dense_15[]
        _visited_in_dense_15 = glam_release!(_visited_in_dense_15, glam_args)
    else
        _visited_in_dense_15 = glam_release!(_visited_in_dense_15, glam_args)
    end
    if __frontier_0_in_dense_22[]
        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
    else
        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
    end
    return (level, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = bfs(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
