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
    Finch.@finch_kernel function kernel_573a705b9e1d41f7b7c6d35f29c83246(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_b939c137b2e74a5c8eb49873a756b031(v0,v1,v2,v3)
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
    Finch.@finch_kernel function kernel_3c95302491114b1a9f21535364ab4be5(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v0,v1,v2
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#4 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#4, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = 1
    Finch.@finch_kernel function kernel_76ba7853406c4a1392719f9c40fda6be(v0,v1,v2,v3,v4,v5,v6,v7)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #init_arg#7 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#0, #init_arg#7, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_5bc49bfd63ba488bbb323c2b366a921d(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v7,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 5
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#14 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #init_arg#14, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_6d903628bb4a405f8c5254107c879826(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= false
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v8,v9,v3,v4,v5,v6,v7
    end
end)

# block kernel 6
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#26 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#6, #frontier_in_dense#8, #init_arg#26, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_65bf9e9238ea473eba2ade2cb34b4fc8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v10,v3,v9,v4,v5,v6,v7,v8
    end
end)

# block kernel 7
# arguments: ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_43a44ae49e1f4bae9109593aaef78220(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v16 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_70d18982cb0244e68741983e2d94a515(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v21)
        for v22 = 1:v14
            v0[v22] |= (v1[v22] * v2[])
        end
        v10 .= false
        for v23 = 1:v13
            v10[v23] <<Finch.initwrite(false)>>= isequal(v0[v23],0)
        end
        v11 .= false
        for v24 = 1:v14
            if !isequal(v1[v24],false)
                for v25 = 1:v16
                    if !isequal(Finch.and(Finch.and(v1[v24],v3[v25,v24]),v10[v25]),false)
                        v11[v25] |= Finch.and(Finch.and(v1[v24],v3[v25,v24]),v10[v25])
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
        return v4,v5,v11,v6,v7,v8,v9,v3,v1,v0,v2,v12,v10
    end
end)

# block kernel 9
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_cb26bd7ed7c94fca81fc36a002b8bc2d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v21 = 1:v13
            v0[v21] |= (v1[v21] * v2[])
        end
        return v3,v4,v5,v1,v6,v7,v8,v9,v10,v0,v2,v11
    end
end)

# block kernel 10
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz#18 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#17 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_to_sparse#17, #unvisited_use_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_16627b567fe041708e4aab486a1e2895(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v22)
        v10 .= false
        for v23 = 1:v14
            v10[v23] <<Finch.initwrite(false)>>= isequal(v0[v23],0)
        end
        v11 .= 0
        for v24 = 1:v22
            v11[] += !isequal(v10[v24],false)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v1,v2,v3,v4,v5,v6,v13,v12,v7,v8,v0,v9,v10
    end
end)

# block kernel 11
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_use_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_327ec67713094f50a4b9bd4e42cc3710(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            if !isequal(v0[v21],false)
                v11[v21] <<Finch.initwrite(false)>>= v0[v21]
            end
        end
        return v1,v2,v3,v4,v5,v11,v6,v7,v8,v9,v10,v0
    end
end)

# block kernel 12
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_51ec1ff8bae248b5adbaffee2c8d2711(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            if !isequal(isequal(v0[v20],0),false)
                v10[v20] <<Finch.initwrite(false)>>= isequal(v0[v20],0)
            end
        end
        return v1,v2,v3,v4,v5,v10,v6,v7,v0,v8,v9
    end
end)

# block kernel 13
# arguments: #unvisited_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_use_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0d76ed7e17114f16809c0326abb532a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v1,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_use_dense#16, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_d82588ec5ebf43efa0022776c148ee49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= v0[v21]
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 15
# arguments: #unvisited_use_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, #unvisited_use_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_28a4c44760fa4764a10ba560239068f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v12,v0,v7,v8,v9,v10,v11
    end
end)

# block kernel 16
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_nnz#30 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_use_dense#28 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_to_sparse#29, ##frontier#0_use_dense#28, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_5e44308d06794481b948da7f50efa8cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
        v10 .= false
        for v23 = 1:v14
            if !isequal(v0[v23],false)
                for v24 = 1:v16
                    v10[v24] |= Finch.and(Finch.and(v0[v23],v1[v24,v23]),v2[v24])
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

# block kernel 17
# arguments: ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#28 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#28, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_0b7a59e640004cf29bd8cb1482596591(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            if !isequal(v0[v21],false)
                v11[v21] <<Finch.initwrite(false)>>= v0[v21]
            end
        end
        return v0,v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 18
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_e49567816fa94b5c8f240519766c514f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    if !isequal(Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[v21]),false)
                        v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[v21])
                    end
                end
            end
        end
        return v3,v10,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 19
# arguments: ##frontier#0_stored#31 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#28 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#28, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_80070a4c5a6f4364b01ac1496e16f07a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v12,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 20
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#28 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#28, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_639358bfb37040a3b20baf14d796d54e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= v0[v21]
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 21
# arguments: ##frontier#0_use_dense#28 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d197c88265ba4500b6fd9369500b6a32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 22
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_nnz#34 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#33 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_to_sparse#33, ##frontier#0_use_dense#32, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_559e530b15a44dfc92199bc1df812846(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
        v10 .= false
        for v23 = 1:v14
            if !isequal(v0[v23],false)
                for v24 = 1:v16
                    v10[v24] |= Finch.and(Finch.and(v0[v23],v1[v24,v23]),v2[Finch.follow(v24)])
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

# block kernel 23
# arguments: ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#32, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_0b7a59e640004cf29bd8cb1482596591

# block kernel 24
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_eb1988337a0b49ca81b5aa9717f926f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    if !isequal(Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[Finch.follow(v21)]),false)
                        v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[Finch.follow(v21)])
                    end
                end
            end
        end
        return v3,v10,v0,v4,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 25
# arguments: ##frontier#0_stored#35 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#32, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_80070a4c5a6f4364b01ac1496e16f07a

# block kernel 26
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#32, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_639358bfb37040a3b20baf14d796d54e

# block kernel 27
# arguments: ##frontier#0_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_d197c88265ba4500b6fd9369500b6a32

# block kernel 28
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_354008df3727472599ade5c432901e2a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v21 = 1:v13
            v0[v21] |= (v1[v21] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v0,v2,v11
    end
end)

# block kernel 29
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#21 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_to_sparse#21, #unvisited_use_dense#20, G, frontier, level, level_idx, unvisited
# reuses kernel_16627b567fe041708e4aab486a1e2895

# block kernel 30
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_use_dense#20, G, frontier, level, level_idx, unvisited
# reuses kernel_327ec67713094f50a4b9bd4e42cc3710

# block kernel 31
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, G, frontier, level, level_idx, unvisited
# reuses kernel_51ec1ff8bae248b5adbaffee2c8d2711

# block kernel 32
# arguments: #unvisited_stored#23 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_use_dense#20, G, frontier, level, level_idx, unvisited
# reuses kernel_0d76ed7e17114f16809c0326abb532a5

# block kernel 33
# arguments: #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_use_dense#20, G, frontier, level, level_idx, unvisited
# reuses kernel_d82588ec5ebf43efa0022776c148ee49

# block kernel 34
# arguments: #unvisited_use_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, #unvisited_use_dense#20, G, frontier, level, level_idx, unvisited
# reuses kernel_28a4c44760fa4764a10ba560239068f6

# block kernel 35
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_nnz#38 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_use_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#37 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_to_sparse#37, ##frontier#0_use_dense#36, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_452cb5348526408fb375acef16dbc1e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
        v10 .= false
        for v23 = 1:v14
            if !isequal(v0[v23],false)
                for v24 = 1:v16
                    v10[v24] |= Finch.and(Finch.and(v0[v23],v1[v24,v23]),v2[v24])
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

# block kernel 36
# arguments: ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#36, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_0b7a59e640004cf29bd8cb1482596591

# block kernel 37
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_253a9dd18bbf4f8aa738d1d4b4ba863b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    if !isequal(Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[v21]),false)
                        v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[v21])
                    end
                end
            end
        end
        return v3,v10,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 38
# arguments: ##frontier#0_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#36, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_80070a4c5a6f4364b01ac1496e16f07a

# block kernel 39
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#36, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_639358bfb37040a3b20baf14d796d54e

# block kernel 40
# arguments: ##frontier#0_use_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_d197c88265ba4500b6fd9369500b6a32

# block kernel 41
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_nnz#42 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_use_dense#40 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#41 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_to_sparse#41, ##frontier#0_use_dense#40, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_9579bd003da4410980d7ee6901681a6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
        v10 .= false
        for v23 = 1:v14
            if !isequal(v0[v23],false)
                for v24 = 1:v16
                    v10[v24] |= Finch.and(Finch.and(v0[v23],v1[v24,v23]),v2[Finch.follow(v24)])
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

# block kernel 42
# arguments: ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#40 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#40, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_0b7a59e640004cf29bd8cb1482596591

# block kernel 43
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_13fde3ab4f9a430e8f3357e8b900cc5a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    if !isequal(Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[Finch.follow(v21)]),false)
                        v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[Finch.follow(v21)])
                    end
                end
            end
        end
        return v3,v10,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 44
# arguments: ##frontier#0_stored#43 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#40 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#40, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_80070a4c5a6f4364b01ac1496e16f07a

# block kernel 45
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#40 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_use_dense#40, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_639358bfb37040a3b20baf14d796d54e

# block kernel 46
# arguments: ##frontier#0_use_dense#40 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_d197c88265ba4500b6fd9369500b6a32

# block kernel 47
# arguments: ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#11 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#10 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_to_sparse#10, #frontier_use_dense#9, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
    Finch.@finch_kernel function kernel_89c3c2899e0d4774945438acf08e2fdf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

# block kernel 48
# arguments: ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_40ccdfbb483841849cb2000811a33a86(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            if !isequal(v0[v21],false)
                v11[v21] <<Finch.initwrite(false)>>= v0[v21]
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 49
# arguments: ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_957004cf2e614de79e695278e719a5a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                v10[v20] <<Finch.initwrite(false)>>= v0[v20]
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 50
# arguments: #frontier_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fea3e3457736466f94e1dda3dc943b05(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v12,v6,v7,v8,v1,v9,v10,v11
    end
end)

# block kernel 51
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_45213d8ed9db46c0a3eee9bd1695abe0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= v0[v21]
        end
        return v1,v2,v3,v11,v4,v5,v6,v7,v0,v8,v9,v10
    end
end)

# block kernel 52
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#11 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#10 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_to_sparse#10, #frontier_use_dense#9, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_d9063edc3c584ee98e2c761f487a0c70(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v22)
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

# block kernel 53
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_c59f7bf0eec44873ade6b1983a0b1cc3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            if !isequal(v0[v21],false)
                v11[v21] <<Finch.initwrite(false)>>= v0[v21]
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 54
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_534f3f2377854646a75bee54df7473f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                v10[v20] <<Finch.initwrite(false)>>= v0[v20]
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 55
# arguments: #frontier_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
# reuses kernel_fea3e3457736466f94e1dda3dc943b05

# block kernel 56
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_use_dense#9, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_1abefcb5a04f4c9bbe61b49014b390ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= v0[v21]
        end
        return v1,v2,v0,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 57
# arguments: #frontier_use_dense#9 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #frontier_use_dense#9, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_52177c3c526b465497b2df00a2721be8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v12,v0,v6,v7,v8,v9,v10,v1,v11
    end
end)

# block kernel 58
# arguments: #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
    Finch.@finch_kernel function kernel_8dbcf33b45174bf4999957707eda4d3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v22 = 1:v13
            v12[] |= v0[v22]
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v12,v11
    end
end)

# block kernel 59
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#13 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#25, ##frontier#0_in_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #unvisited_alt#13, #unvisited_in_dense#15, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
    Finch.@finch_kernel function kernel_898e9e60d309421390c862b65ffe3f29(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v22 = 1:v13
            v12[] |= v0[v22]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v12,v11
    end
end)

# block kernel 60
# arguments: #unvisited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_in_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#24 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_in_dense#27, #unvisited_in_alt#24, level
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f168a35e49c64d4facdc32b0d7ad2c3f(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))

function bfs(G, source)
    local _init_arg_1, frontier, _init_arg_2, level, _init_arg_3, unvisited, level_idx, nonempty, _init_arg_4, _frontier_0, _init_arg_7, _frontier_alt_6, _frontier_in_dense_8, _init_arg_14, _unvisited_alt_13, _unvisited_in_dense_15, _init_arg_26, __frontier_0_alt_25, __frontier_0_in_dense_27, _unvisited_nnz_18, _unvisited_use_dense_16, _unvisited_to_sparse_17, _unvisited_stored_19, __frontier_0_nnz_30, __frontier_0_use_dense_28, __frontier_0_to_sparse_29, __frontier_0_stored_31, __frontier_0_nnz_34, __frontier_0_use_dense_32, __frontier_0_to_sparse_33, __frontier_0_stored_35, _unvisited_nnz_22, _unvisited_use_dense_20, _unvisited_to_sparse_21, _unvisited_stored_23, __frontier_0_nnz_38, __frontier_0_use_dense_36, __frontier_0_to_sparse_37, __frontier_0_stored_39, __frontier_0_nnz_42, __frontier_0_use_dense_40, __frontier_0_to_sparse_41, __frontier_0_stored_43, _frontier_nnz_11, _frontier_use_dense_9, _frontier_to_sparse_10, _frontier_stored_12, _unvisited_in_alt_24
    glam_args = (G, source, )
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, G, source, ) = kernel_573a705b9e1d41f7b7c6d35f29c83246(G, source, _init_arg_1)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1[]))), Int(_init_arg_1[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    _init_arg_2 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2, G, frontier, ) = kernel_b939c137b2e74a5c8eb49873a756b031(frontier, source, G, _init_arg_2)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_2[]))), Int(_init_arg_2[])))
    _init_arg_2 = glam_release!(_init_arg_2, glam_args)
    _init_arg_3 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_3, G, frontier, level, ) = kernel_3c95302491114b1a9f21535364ab4be5(G, frontier, level, _init_arg_3)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_3[]))), Int(_init_arg_3[])))
    _init_arg_3 = glam_release!(_init_arg_3, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_76ba7853406c4a1392719f9c40fda6be(frontier, G, level, unvisited, level_idx, nonempty, _init_arg_4, finch_size(frontier, 0))
    _frontier_0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_4[]))), Int(_init_arg_4[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_4[])), Finch.PlusOneVector(Int64[])))
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    _init_arg_7 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _init_arg_7, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_5bc49bfd63ba488bbb323c2b366a921d(frontier, _frontier_0, G, level, level_idx, nonempty, unvisited, _init_arg_7)
    _frontier_alt_6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_7[]))), Int(_init_arg_7[])))
    _init_arg_7 = glam_release!(_init_arg_7, glam_args)
    _frontier_in_dense_8 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_14 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _frontier_alt_6, _frontier_in_dense_8, _init_arg_14, G, frontier, level, level_idx, nonempty, ) = kernel_6d903628bb4a405f8c5254107c879826(unvisited, _frontier_0, _frontier_alt_6, G, frontier, level, level_idx, nonempty, _frontier_in_dense_8, _init_arg_14)
    unvisited = glam_release!(unvisited, glam_args)
    _unvisited_alt_13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_14[]))), Int(_init_arg_14[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14[])), Finch.PlusOneVector(Int64[])))
    _init_arg_14 = glam_release!(_init_arg_14, glam_args)
    _unvisited_in_dense_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_6, _frontier_in_dense_8, _init_arg_26, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, nonempty, ) = kernel_65bf9e9238ea473eba2ade2cb34b4fc8(_frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, G, frontier, level, level_idx, nonempty, _unvisited_in_dense_15, _init_arg_26)
    _frontier_0 = glam_release!(_frontier_0, glam_args)
    __frontier_0_alt_25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_26[]))), Int(_init_arg_26[])))
    _init_arg_26 = glam_release!(_init_arg_26, glam_args)
    __frontier_0_in_dense_27 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, nonempty, ) = kernel_43a44ae49e1f4bae9109593aaef78220(__frontier_0_alt_25, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, nonempty, __frontier_0_in_dense_27)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
        nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_70d18982cb0244e68741983e2d94a515(level, frontier, level_idx, G, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, unvisited, _frontier_0, nonempty, finch_size(level, 0), finch_size(frontier, 0), finch_size(G, 1), finch_size(_frontier_0, 0))
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_8[]
                (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_cb26bd7ed7c94fca81fc36a002b8bc2d(level, _frontier_alt_6, level_idx, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, unvisited, finch_size(_frontier_alt_6, 0))
                if _unvisited_in_dense_15[]
                    _unvisited_in_dense_15 = glam_release!(_unvisited_in_dense_15, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
                    _unvisited_nnz_18 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_17 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_to_sparse_17, _unvisited_use_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_16627b567fe041708e4aab486a1e2895(level, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, G, frontier, level_idx, unvisited, _unvisited_nnz_18, _unvisited_use_dense_16, _unvisited_to_sparse_17, finch_size(level, 0), finch_size(unvisited, 0))
                    _unvisited_nnz_18 = glam_release!(_unvisited_nnz_18, glam_args)
                    if _unvisited_to_sparse_17[]
                        _unvisited_to_sparse_17 = glam_release!(_unvisited_to_sparse_17, glam_args)
                        _unvisited_alt_13 = glam_release!(_unvisited_alt_13, glam_args)
                        _unvisited_alt_13 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_use_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_327ec67713094f50a4b9bd4e42cc3710(unvisited, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_use_dense_16, G, frontier, level, level_idx, _unvisited_alt_13, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_17 = glam_release!(_unvisited_to_sparse_17, glam_args)
                    end
                else
                    _unvisited_in_dense_15 = glam_release!(_unvisited_in_dense_15, glam_args)
                    _unvisited_alt_13 = glam_release!(_unvisited_alt_13, glam_args)
                    _unvisited_alt_13 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, G, frontier, level, level_idx, unvisited, ) = kernel_51ec1ff8bae248b5adbaffee2c8d2711(level, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, G, frontier, level_idx, unvisited, _unvisited_alt_13, finch_size(level, 0))
                    _unvisited_stored_19 = glam_dimension_size(_unvisited_alt_13, 0)
                    _unvisited_use_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_use_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_0d76ed7e17114f16809c0326abb532a5(_unvisited_stored_19, _unvisited_alt_13, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_16)
                    _unvisited_stored_19 = glam_release!(_unvisited_stored_19, glam_args)
                    if _unvisited_use_dense_16[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_unvisited_alt_13, 0), ))
                        (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_use_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_d82588ec5ebf43efa0022776c148ee49(_unvisited_alt_13, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_use_dense_16, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_13, 0))
                    end
                end
                _unvisited_in_dense_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, _unvisited_use_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_28a4c44760fa4764a10ba560239068f6(_unvisited_use_dense_16, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_15)
                if _unvisited_use_dense_16[]
                    _unvisited_use_dense_16 = glam_release!(_unvisited_use_dense_16, glam_args)
                    if __frontier_0_in_dense_27[]
                        __frontier_0_in_dense_27 = glam_release!(__frontier_0_in_dense_27, glam_args)
                        __frontier_0_alt_25 = glam_release!(__frontier_0_alt_25, glam_args)
                        __frontier_0_alt_25 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        __frontier_0_nnz_30 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_0_use_dense_28 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_0_to_sparse_29 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_25, __frontier_0_to_sparse_29, __frontier_0_use_dense_28, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_5e44308d06794481b948da7f50efa8cc(_frontier_alt_6, G, unvisited, _frontier_0, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, frontier, level, level_idx, __frontier_0_alt_25, __frontier_0_nnz_30, __frontier_0_use_dense_28, __frontier_0_to_sparse_29, finch_size(_frontier_alt_6, 0), finch_size(G, 1), finch_size(__frontier_0_alt_25, 0))
                        __frontier_0_nnz_30 = glam_release!(__frontier_0_nnz_30, glam_args)
                        if __frontier_0_to_sparse_29[]
                            __frontier_0_to_sparse_29 = glam_release!(__frontier_0_to_sparse_29, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_25, 0), ))
                            (__frontier_0_alt_25, __frontier_0_use_dense_28, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_0b7a59e640004cf29bd8cb1482596591(__frontier_0_alt_25, __frontier_0_use_dense_28, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_25, 0))
                        else
                            __frontier_0_to_sparse_29 = glam_release!(__frontier_0_to_sparse_29, glam_args)
                        end
                    else
                        __frontier_0_in_dense_27 = glam_release!(__frontier_0_in_dense_27, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__frontier_0_alt_25, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_e49567816fa94b5c8f240519766c514f(_frontier_alt_6, G, unvisited, __frontier_0_alt_25, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, frontier, level, level_idx, _frontier_0, finch_size(_frontier_alt_6, 0), finch_size(G, 1))
                        __frontier_0_stored_31 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_28 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_25, __frontier_0_use_dense_28, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_80070a4c5a6f4364b01ac1496e16f07a(__frontier_0_stored_31, _frontier_0, __frontier_0_alt_25, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_28)
                        __frontier_0_stored_31 = glam_release!(__frontier_0_stored_31, glam_args)
                        if __frontier_0_use_dense_28[]
                            __frontier_0_alt_25 = glam_release!(__frontier_0_alt_25, glam_args)
                            __frontier_0_alt_25 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_25, __frontier_0_use_dense_28, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_639358bfb37040a3b20baf14d796d54e(_frontier_0, __frontier_0_use_dense_28, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_alt_25, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_27 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_d197c88265ba4500b6fd9369500b6a32(__frontier_0_use_dense_28, __frontier_0_alt_25, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_27)
                    __frontier_0_use_dense_28 = glam_release!(__frontier_0_use_dense_28, glam_args)
                else
                    _unvisited_use_dense_16 = glam_release!(_unvisited_use_dense_16, glam_args)
                    if __frontier_0_in_dense_27[]
                        __frontier_0_in_dense_27 = glam_release!(__frontier_0_in_dense_27, glam_args)
                        __frontier_0_alt_25 = glam_release!(__frontier_0_alt_25, glam_args)
                        __frontier_0_alt_25 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        __frontier_0_nnz_34 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_0_use_dense_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_0_to_sparse_33 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_25, __frontier_0_to_sparse_33, __frontier_0_use_dense_32, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_559e530b15a44dfc92199bc1df812846(_frontier_alt_6, G, _unvisited_alt_13, _frontier_0, _frontier_in_dense_8, _unvisited_in_dense_15, frontier, level, level_idx, unvisited, __frontier_0_alt_25, __frontier_0_nnz_34, __frontier_0_use_dense_32, __frontier_0_to_sparse_33, finch_size(_frontier_alt_6, 0), finch_size(G, 1), finch_size(__frontier_0_alt_25, 0))
                        __frontier_0_nnz_34 = glam_release!(__frontier_0_nnz_34, glam_args)
                        if __frontier_0_to_sparse_33[]
                            __frontier_0_to_sparse_33 = glam_release!(__frontier_0_to_sparse_33, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_25, 0), ))
                            (__frontier_0_alt_25, __frontier_0_use_dense_32, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_0b7a59e640004cf29bd8cb1482596591(__frontier_0_alt_25, __frontier_0_use_dense_32, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_25, 0))
                        else
                            __frontier_0_to_sparse_33 = glam_release!(__frontier_0_to_sparse_33, glam_args)
                        end
                    else
                        __frontier_0_in_dense_27 = glam_release!(__frontier_0_in_dense_27, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__frontier_0_alt_25, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_eb1988337a0b49ca81b5aa9717f926f8(_frontier_alt_6, G, _unvisited_alt_13, __frontier_0_alt_25, _frontier_in_dense_8, _unvisited_in_dense_15, frontier, level, level_idx, unvisited, _frontier_0, finch_size(_frontier_alt_6, 0), finch_size(G, 1))
                        __frontier_0_stored_35 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_25, __frontier_0_use_dense_32, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_80070a4c5a6f4364b01ac1496e16f07a(__frontier_0_stored_35, _frontier_0, __frontier_0_alt_25, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_32)
                        __frontier_0_stored_35 = glam_release!(__frontier_0_stored_35, glam_args)
                        if __frontier_0_use_dense_32[]
                            __frontier_0_alt_25 = glam_release!(__frontier_0_alt_25, glam_args)
                            __frontier_0_alt_25 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_25, __frontier_0_use_dense_32, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_639358bfb37040a3b20baf14d796d54e(_frontier_0, __frontier_0_use_dense_32, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_alt_25, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_27 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_d197c88265ba4500b6fd9369500b6a32(__frontier_0_use_dense_32, __frontier_0_alt_25, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_27)
                    __frontier_0_use_dense_32 = glam_release!(__frontier_0_use_dense_32, glam_args)
                end
            else
                (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_354008df3727472599ade5c432901e2a(level, frontier, level_idx, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, unvisited, finch_size(frontier, 0))
                if _unvisited_in_dense_15[]
                    _unvisited_in_dense_15 = glam_release!(_unvisited_in_dense_15, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
                    _unvisited_nnz_22 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_20 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_21 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_to_sparse_21, _unvisited_use_dense_20, G, frontier, level, level_idx, unvisited, ) = kernel_16627b567fe041708e4aab486a1e2895(level, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, G, frontier, level_idx, unvisited, _unvisited_nnz_22, _unvisited_use_dense_20, _unvisited_to_sparse_21, finch_size(level, 0), finch_size(unvisited, 0))
                    _unvisited_nnz_22 = glam_release!(_unvisited_nnz_22, glam_args)
                    if _unvisited_to_sparse_21[]
                        _unvisited_to_sparse_21 = glam_release!(_unvisited_to_sparse_21, glam_args)
                        _unvisited_alt_13 = glam_release!(_unvisited_alt_13, glam_args)
                        _unvisited_alt_13 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_use_dense_20, G, frontier, level, level_idx, unvisited, ) = kernel_327ec67713094f50a4b9bd4e42cc3710(unvisited, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_use_dense_20, G, frontier, level, level_idx, _unvisited_alt_13, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_21 = glam_release!(_unvisited_to_sparse_21, glam_args)
                    end
                else
                    _unvisited_in_dense_15 = glam_release!(_unvisited_in_dense_15, glam_args)
                    _unvisited_alt_13 = glam_release!(_unvisited_alt_13, glam_args)
                    _unvisited_alt_13 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, G, frontier, level, level_idx, unvisited, ) = kernel_51ec1ff8bae248b5adbaffee2c8d2711(level, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, G, frontier, level_idx, unvisited, _unvisited_alt_13, finch_size(level, 0))
                    _unvisited_stored_23 = glam_dimension_size(_unvisited_alt_13, 0)
                    _unvisited_use_dense_20 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_use_dense_20, G, frontier, level, level_idx, unvisited, ) = kernel_0d76ed7e17114f16809c0326abb532a5(_unvisited_stored_23, _unvisited_alt_13, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_20)
                    _unvisited_stored_23 = glam_release!(_unvisited_stored_23, glam_args)
                    if _unvisited_use_dense_20[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_unvisited_alt_13, 0), ))
                        (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_use_dense_20, G, frontier, level, level_idx, unvisited, ) = kernel_d82588ec5ebf43efa0022776c148ee49(_unvisited_alt_13, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_use_dense_20, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_13, 0))
                    end
                end
                _unvisited_in_dense_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, _unvisited_use_dense_20, G, frontier, level, level_idx, unvisited, ) = kernel_28a4c44760fa4764a10ba560239068f6(_unvisited_use_dense_20, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_15)
                if _unvisited_use_dense_20[]
                    _unvisited_use_dense_20 = glam_release!(_unvisited_use_dense_20, glam_args)
                    if __frontier_0_in_dense_27[]
                        __frontier_0_in_dense_27 = glam_release!(__frontier_0_in_dense_27, glam_args)
                        __frontier_0_alt_25 = glam_release!(__frontier_0_alt_25, glam_args)
                        __frontier_0_alt_25 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        __frontier_0_nnz_38 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_0_use_dense_36 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_0_to_sparse_37 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_25, __frontier_0_to_sparse_37, __frontier_0_use_dense_36, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_452cb5348526408fb375acef16dbc1e5(frontier, G, unvisited, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, level, level_idx, __frontier_0_alt_25, __frontier_0_nnz_38, __frontier_0_use_dense_36, __frontier_0_to_sparse_37, finch_size(frontier, 0), finch_size(G, 1), finch_size(__frontier_0_alt_25, 0))
                        __frontier_0_nnz_38 = glam_release!(__frontier_0_nnz_38, glam_args)
                        if __frontier_0_to_sparse_37[]
                            __frontier_0_to_sparse_37 = glam_release!(__frontier_0_to_sparse_37, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_25, 0), ))
                            (__frontier_0_alt_25, __frontier_0_use_dense_36, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_0b7a59e640004cf29bd8cb1482596591(__frontier_0_alt_25, __frontier_0_use_dense_36, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_25, 0))
                        else
                            __frontier_0_to_sparse_37 = glam_release!(__frontier_0_to_sparse_37, glam_args)
                        end
                    else
                        __frontier_0_in_dense_27 = glam_release!(__frontier_0_in_dense_27, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__frontier_0_alt_25, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_253a9dd18bbf4f8aa738d1d4b4ba863b(frontier, G, unvisited, __frontier_0_alt_25, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, level, level_idx, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_0_stored_39 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_36 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_25, __frontier_0_use_dense_36, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_80070a4c5a6f4364b01ac1496e16f07a(__frontier_0_stored_39, _frontier_0, __frontier_0_alt_25, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_36)
                        __frontier_0_stored_39 = glam_release!(__frontier_0_stored_39, glam_args)
                        if __frontier_0_use_dense_36[]
                            __frontier_0_alt_25 = glam_release!(__frontier_0_alt_25, glam_args)
                            __frontier_0_alt_25 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_25, __frontier_0_use_dense_36, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_639358bfb37040a3b20baf14d796d54e(_frontier_0, __frontier_0_use_dense_36, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_alt_25, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_27 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_d197c88265ba4500b6fd9369500b6a32(__frontier_0_use_dense_36, __frontier_0_alt_25, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_27)
                    __frontier_0_use_dense_36 = glam_release!(__frontier_0_use_dense_36, glam_args)
                else
                    _unvisited_use_dense_20 = glam_release!(_unvisited_use_dense_20, glam_args)
                    if __frontier_0_in_dense_27[]
                        __frontier_0_in_dense_27 = glam_release!(__frontier_0_in_dense_27, glam_args)
                        __frontier_0_alt_25 = glam_release!(__frontier_0_alt_25, glam_args)
                        __frontier_0_alt_25 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        __frontier_0_nnz_42 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_0_use_dense_40 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_0_to_sparse_41 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_25, __frontier_0_to_sparse_41, __frontier_0_use_dense_40, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_9579bd003da4410980d7ee6901681a6f(frontier, G, _unvisited_alt_13, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_in_dense_15, level, level_idx, unvisited, __frontier_0_alt_25, __frontier_0_nnz_42, __frontier_0_use_dense_40, __frontier_0_to_sparse_41, finch_size(frontier, 0), finch_size(G, 1), finch_size(__frontier_0_alt_25, 0))
                        __frontier_0_nnz_42 = glam_release!(__frontier_0_nnz_42, glam_args)
                        if __frontier_0_to_sparse_41[]
                            __frontier_0_to_sparse_41 = glam_release!(__frontier_0_to_sparse_41, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_25, 0), ))
                            (__frontier_0_alt_25, __frontier_0_use_dense_40, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_0b7a59e640004cf29bd8cb1482596591(__frontier_0_alt_25, __frontier_0_use_dense_40, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_25, 0))
                        else
                            __frontier_0_to_sparse_41 = glam_release!(__frontier_0_to_sparse_41, glam_args)
                        end
                    else
                        __frontier_0_in_dense_27 = glam_release!(__frontier_0_in_dense_27, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__frontier_0_alt_25, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_13fde3ab4f9a430e8f3357e8b900cc5a(frontier, G, _unvisited_alt_13, __frontier_0_alt_25, _frontier_alt_6, _frontier_in_dense_8, _unvisited_in_dense_15, level, level_idx, unvisited, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_0_stored_43 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_40 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_25, __frontier_0_use_dense_40, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_80070a4c5a6f4364b01ac1496e16f07a(__frontier_0_stored_43, _frontier_0, __frontier_0_alt_25, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_40)
                        __frontier_0_stored_43 = glam_release!(__frontier_0_stored_43, glam_args)
                        if __frontier_0_use_dense_40[]
                            __frontier_0_alt_25 = glam_release!(__frontier_0_alt_25, glam_args)
                            __frontier_0_alt_25 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_25, __frontier_0_use_dense_40, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_639358bfb37040a3b20baf14d796d54e(_frontier_0, __frontier_0_use_dense_40, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_alt_25, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_27 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_d197c88265ba4500b6fd9369500b6a32(__frontier_0_use_dense_40, __frontier_0_alt_25, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_27)
                    __frontier_0_use_dense_40 = glam_release!(__frontier_0_use_dense_40, glam_args)
                end
            end
            if __frontier_0_in_dense_27[]
                if _frontier_in_dense_8[]
                    _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
                    _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
                    _frontier_alt_6 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_25, 0), ))
                    _frontier_nnz_11 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_9 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _frontier_to_sparse_10 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_to_sparse_10, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_89c3c2899e0d4774945438acf08e2fdf(__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, _frontier_alt_6, _frontier_nnz_11, _frontier_use_dense_9, _frontier_to_sparse_10, finch_size(__frontier_0_alt_25, 0))
                    _frontier_nnz_11 = glam_release!(_frontier_nnz_11, glam_args)
                    if _frontier_to_sparse_10[]
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_25, 0), ))
                        (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_40ccdfbb483841849cb2000811a33a86(__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, level, level_idx, unvisited, frontier, finch_size(__frontier_0_alt_25, 0))
                    else
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                    end
                else
                    _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_25, 0), ))
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_957004cf2e614de79e695278e719a5a7(__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _unvisited_alt_13, _unvisited_in_dense_15, G, level, level_idx, unvisited, frontier, finch_size(__frontier_0_alt_25, 0))
                    _frontier_stored_12 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_9 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_fea3e3457736466f94e1dda3dc943b05(_frontier_stored_12, frontier, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _unvisited_alt_13, _unvisited_in_dense_15, G, level, level_idx, unvisited, _frontier_use_dense_9)
                    _frontier_stored_12 = glam_release!(_frontier_stored_12, glam_args)
                    if _frontier_use_dense_9[]
                        _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
                        _frontier_alt_6 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                        (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_45213d8ed9db46c0a3eee9bd1695abe0(frontier, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, level, level_idx, unvisited, _frontier_alt_6, finch_size(frontier, 0))
                    end
                end
            else
                if _frontier_in_dense_8[]
                    _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
                    _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
                    _frontier_alt_6 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_0, 0), ))
                    _frontier_nnz_11 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_9 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _frontier_to_sparse_10 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_to_sparse_10, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_d9063edc3c584ee98e2c761f487a0c70(_frontier_0, __frontier_0_alt_25, __frontier_0_in_dense_27, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, _frontier_alt_6, _frontier_nnz_11, _frontier_use_dense_9, _frontier_to_sparse_10, finch_size(_frontier_0, 0), finch_size(_frontier_alt_6, 0))
                    _frontier_nnz_11 = glam_release!(_frontier_nnz_11, glam_args)
                    if _frontier_to_sparse_10[]
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_6, 0), ))
                        (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_c59f7bf0eec44873ade6b1983a0b1cc3(_frontier_alt_6, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_6, 0))
                    else
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                    end
                else
                    _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_534f3f2377854646a75bee54df7473f7(_frontier_0, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_alt_6, _unvisited_alt_13, _unvisited_in_dense_15, G, level, level_idx, unvisited, frontier, finch_size(_frontier_0, 0))
                    _frontier_stored_12 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_9 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_fea3e3457736466f94e1dda3dc943b05(_frontier_stored_12, frontier, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _unvisited_alt_13, _unvisited_in_dense_15, G, level, level_idx, unvisited, _frontier_use_dense_9)
                    _frontier_stored_12 = glam_release!(_frontier_stored_12, glam_args)
                    if _frontier_use_dense_9[]
                        _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
                        _frontier_alt_6 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_0, 0), ))
                        (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_1abefcb5a04f4c9bbe61b49014b390ca(_frontier_0, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, _frontier_alt_6, finch_size(_frontier_0, 0))
                    end
                end
            end
            _frontier_in_dense_8 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _frontier_use_dense_9, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_52177c3c526b465497b2df00a2721be8(_frontier_use_dense_9, level_idx, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, unvisited, _frontier_in_dense_8)
            if _frontier_use_dense_9[]
                _frontier_use_dense_9 = glam_release!(_frontier_use_dense_9, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_8dbcf33b45174bf4999957707eda4d3f(_frontier_alt_6, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, unvisited, nonempty, finch_size(_frontier_alt_6, 0))
            else
                _frontier_use_dense_9 = glam_release!(_frontier_use_dense_9, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_898e9e60d309421390c862b65ffe3f29(frontier, __frontier_0_alt_25, __frontier_0_in_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _unvisited_alt_13, _unvisited_in_dense_15, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_0_alt_25 = glam_release!(__frontier_0_alt_25, glam_args)
    _frontier_0 = glam_release!(_frontier_0, glam_args)
    _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
    _unvisited_alt_13 = glam_release!(_unvisited_alt_13, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_8[]
        _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
    else
        _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
    end
    _unvisited_in_alt_24 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_0_in_dense_27, _unvisited_in_alt_24, level, ) = kernel_f168a35e49c64d4facdc32b0d7ad2c3f(_unvisited_in_dense_15, __frontier_0_in_dense_27, level, _unvisited_in_alt_24)
    _unvisited_in_dense_15 = glam_release!(_unvisited_in_dense_15, glam_args)
    if _unvisited_in_alt_24[]
        _unvisited_in_alt_24 = glam_release!(_unvisited_in_alt_24, glam_args)
    else
        _unvisited_in_alt_24 = glam_release!(_unvisited_in_alt_24, glam_args)
    end
    if __frontier_0_in_dense_27[]
        __frontier_0_in_dense_27 = glam_release!(__frontier_0_in_dense_27, glam_args)
    else
        __frontier_0_in_dense_27 = glam_release!(__frontier_0_in_dense_27, glam_args)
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
