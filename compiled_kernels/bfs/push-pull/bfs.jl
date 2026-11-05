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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2038 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2038, G, source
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#2039 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2039, G, frontier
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#2040 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2040, G, frontier, level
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#2041 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2041, G, frontier, level, level_idx, nonempty, unvisited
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #init_arg#2044 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#2037, #init_arg#2044, G, frontier, level, level_idx, nonempty, unvisited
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#2051 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #init_arg#2051, G, frontier, level, level_idx, nonempty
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
# arguments: #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#2063 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#2043, #frontier_in_dense#2045, #init_arg#2063, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, nonempty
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
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, nonempty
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
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, nonempty, unvisited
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
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = 1
    Finch.@finch_kernel function kernel_8e6d2ba0fb0b4fc18bc5ffca09e198c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        for v33 = 1:v23
            v0[v33] |= (v1[v33] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v20,v0,v2,v21
    end
end)

# block kernel 10
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz#2055 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#2053 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2054 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_to_sparse#2054, #unvisited_use_dense#2053, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_5c68b24f7c3b4006baeb28b9fb61d8fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v34)
        v20 .= false
        for v35 = 1:v24
            v20[v35] <<Finch.initwrite(false)>>= isequal(v0[v35],0)
        end
        v21 .= 0
        for v36 = 1:v34
            v21[] += !isequal(v20[v36],false)
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > (0.1 * finch_size(v20,0)))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v22,v17,v18,v0,v19,v20
    end
end)

# block kernel 11
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#2053 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_use_dense#2053, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
    Finch.@finch_kernel function kernel_2a1b32e57b5c4a9dbfcb4f2368ebd136(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            if !isequal(v0[v33],false)
                v21[v33] <<Finch.initwrite(false)>>= v0[v33]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v16,v17,v18,v19,v20,v0
    end
end)

# block kernel 12
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_f2752c5635a947659b347c0636c8e79f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            if !isequal(isequal(v0[v32],0),false)
                v20[v32] <<Finch.initwrite(false)>>= isequal(v0[v32],0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v20,v16,v17,v0,v18,v19
    end
end)

# block kernel 13
# arguments: #unvisited_stored#2056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2053 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_use_dense#2053, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_29bd121e2aa24dbea85326dd4633dc30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v22,v17,v18,v19,v20,v21
    end
end)

# block kernel 14
# arguments: #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#2053 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_use_dense#2053, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_50a18f0f8fb24ba3805b8e1dadd32c12(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 15
# arguments: #unvisited_use_dense#2053 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, #unvisited_use_dense#2053, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0c6b5718a0cd447caecfe6f48607110a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22,v0,v17,v18,v19,v20,v21
    end
end)

# block kernel 16
# arguments: #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2085 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2086 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #push_pull_condition#2086, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e7f0411153b64c53868ef510077f4c18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v20[] <= v21[])
        return v3,v6,v7,v8,v9,v10,v11,v12,v0,v5,v13,v2,v14,v22,v15,v16,v4,v17,v18,v19,v1
    end
end)

# block kernel 17
# arguments: #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#2958 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_78e0d4c1d5414c7e9525bafdac6e6c2f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if !isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[v34],v1[v34,v33]),v2[v33])
                end
                v20[v33] |= v21[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v2
    end
end)

# block kernel 18
# arguments: #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_13966d78db2c43888ce57dbd35c25d35(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[v33])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v0,v14,v15,v16,v1,v17,v18,v19,v2
    end
end)

# block kernel 19
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_nnz#2067 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2037_use_dense#2065 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2037_to_sparse#2066 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_to_sparse#2066, ##frontier#2037_use_dense#2065, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
    Finch.@finch_kernel function kernel_2f8ad78ac1124573a44ab56fd26f5df2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= 0
        for v35 = 1:v24
            v21[] += !isequal(v0[v35],false)
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > (0.1 * finch_size(v0,0)))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v23,v22,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 20
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_use_dense#2065 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2065, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
    Finch.@finch_kernel function kernel_754a281b6a6243bab1735c1570b74632(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            if !isequal(v0[v33],false)
                v21[v33] <<Finch.initwrite(false)>>= v0[v33]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v21,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 21
# arguments: #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2090 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2091 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2092 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier_alt#2043, #frontier_in_dense#2045, #push_pull_condition#2092, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fa85f1299bea41529ed3f8fda770e13b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v20[] <= v21[])
        return v6,v3,v7,v8,v9,v10,v11,v12,v13,v0,v5,v2,v14,v22,v15,v16,v4,v17,v18,v19,v1
    end
end)

# block kernel 22
# arguments: #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#3187 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_1b88893fcb0c4a09981f25fc1f6f20d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if !isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[v34],v1[v34,v33]),v2[v33])
                end
                if !isequal(v21[],false)
                    v20[v33] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v0,v13,v14,v15,v16,v17,v18,v19,v2
    end
end)

# block kernel 23
# arguments: #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_15be41ef9e344b348b150bb655f5d23a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    if !isequal(Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[v33]),false)
                        v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[v33])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v0,v14,v15,v16,v1,v17,v18,v19,v2
    end
end)

# block kernel 24
# arguments: ##frontier#2037_stored#2068 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_use_dense#2065 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2065, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bc9c2e1909b94bfb8805dbf5643f7d60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v22,v11,v12,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 25
# arguments: #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_use_dense#2065 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2065, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_ba474f2f85524c238da7c7ccf68409d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 26
# arguments: ##frontier#2037_use_dense#2065 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_56075536b0674489aef54378f75dd4e6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v22,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 27
# arguments: #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#2050_stored#2094 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2099 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #push_pull_condition#2099, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bacdf0acc1764be9816adc9378234f02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v6,v7,v3,v8,v9,v10,v11,v12,v0,v5,v13,v2,v14,v23,v15,v16,v4,v17,v18,v19,v20
    end
end)

# block kernel 28
# arguments: #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#3528 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_c4773e4438514a4f83bb17ebc609c713(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if !isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[v34],v1[v34,v33]),v2[v33])
                end
                v20[v33] |= v21[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v0,v13,v2,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 29
# arguments: #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_d478363a079e44619dd156aab2df37d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[Finch.follow(v33)])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v0,v14,v2,v15,v1,v16,v17,v18,v19
    end
end)

# block kernel 30
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_nnz#2071 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2037_use_dense#2069 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2037_to_sparse#2070 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_to_sparse#2070, ##frontier#2037_use_dense#2069, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_2f8ad78ac1124573a44ab56fd26f5df2

# block kernel 31
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_use_dense#2069 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2069, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_754a281b6a6243bab1735c1570b74632

# block kernel 32
# arguments: #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#2050_stored#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2106 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier_alt#2043, #frontier_in_dense#2045, #push_pull_condition#2106, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_901dda704412444c8fe2fc5d569af51d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v6,v7,v8,v3,v9,v10,v11,v12,v13,v0,v5,v2,v14,v23,v15,v16,v4,v17,v18,v19,v20
    end
end)

# block kernel 33
# arguments: #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#3815 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_3464181116cf42cab95b9df7914e7fcb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if !isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[v34],v1[v34,v33]),v2[v33])
                end
                if !isequal(v21[],false)
                    v20[v33] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v0,v13,v2,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 34
# arguments: #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_44f5b7a4d04745f3aec239444e80434e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    if !isequal(Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[Finch.follow(v33)]),false)
                        v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[Finch.follow(v33)])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v0,v14,v2,v15,v1,v16,v17,v18,v19
    end
end)

# block kernel 35
# arguments: ##frontier#2037_stored#2072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_use_dense#2069 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2069, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_bc9c2e1909b94bfb8805dbf5643f7d60

# block kernel 36
# arguments: #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_use_dense#2069 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2069, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_ba474f2f85524c238da7c7ccf68409d3

# block kernel 37
# arguments: ##frontier#2037_use_dense#2069 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_56075536b0674489aef54378f75dd4e6

# block kernel 38
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = 1
    Finch.@finch_kernel function kernel_c6731971ae414646b0693ef8622adc94(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        for v33 = 1:v23
            v0[v33] |= (v1[v33] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v1,v0,v2,v21
    end
end)

# block kernel 39
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz#2059 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#2057 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2058 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_to_sparse#2058, #unvisited_use_dense#2057, G, frontier, level, level_idx, unvisited
# reuses kernel_5c68b24f7c3b4006baeb28b9fb61d8fd

# block kernel 40
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#2057 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_use_dense#2057, G, frontier, level, level_idx, unvisited
# reuses kernel_2a1b32e57b5c4a9dbfcb4f2368ebd136

# block kernel 41
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, G, frontier, level, level_idx, unvisited
# reuses kernel_f2752c5635a947659b347c0636c8e79f

# block kernel 42
# arguments: #unvisited_stored#2060 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2057 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_use_dense#2057, G, frontier, level, level_idx, unvisited
# reuses kernel_29bd121e2aa24dbea85326dd4633dc30

# block kernel 43
# arguments: #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#2057 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_use_dense#2057, G, frontier, level, level_idx, unvisited
# reuses kernel_50a18f0f8fb24ba3805b8e1dadd32c12

# block kernel 44
# arguments: #unvisited_use_dense#2057 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, #unvisited_use_dense#2057, G, frontier, level, level_idx, unvisited
# reuses kernel_0c6b5718a0cd447caecfe6f48607110a

# block kernel 45
# arguments: #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#2108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2113 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #push_pull_condition#2113, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a1d0cf71fec14aa190dbf453073e6385(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v6,v7,v8,v9,v3,v10,v11,v12,v0,v5,v13,v14,v15,v23,v16,v17,v4,v18,v19,v20,v1
    end
end)

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#4497 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_bb4e190181bc4522ac3ec0b5a8f0f68c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if !isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[Finch.follow(v34)],v1[v34,v33]),v2[v33])
                end
                v20[v33] |= v21[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v13,v14,v15,v16,v17,v0,v18,v19,v2
    end
end)

# block kernel 47
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_0f4e9b0bf84a49adba837bd8a4967859(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[v33])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v14,v15,v16,v17,v1,v0,v18,v19,v2
    end
end)

# block kernel 48
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_nnz#2075 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2037_use_dense#2073 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2037_to_sparse#2074 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_to_sparse#2074, ##frontier#2037_use_dense#2073, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_2f8ad78ac1124573a44ab56fd26f5df2

# block kernel 49
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_use_dense#2073 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2073, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_754a281b6a6243bab1735c1570b74632

# block kernel 50
# arguments: #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#2115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2118 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2120 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier_alt#2043, #frontier_in_dense#2045, #push_pull_condition#2120, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7b10f5d73ee745129e0e954422603ec9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v6,v7,v8,v9,v10,v3,v11,v12,v13,v0,v5,v14,v15,v23,v16,v17,v4,v18,v19,v20,v1
    end
end)

# block kernel 51
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4784 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_8750a8f017cd49fe98d5444513c2e328(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if !isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[Finch.follow(v34)],v1[v34,v33]),v2[v33])
                end
                if !isequal(v21[],false)
                    v20[v33] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v13,v14,v15,v16,v17,v0,v18,v19,v2
    end
end)

# block kernel 52
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_8f4564291c664146af67a4a8edf2db5a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    if !isequal(Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[v33]),false)
                        v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[v33])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v14,v15,v16,v17,v1,v0,v18,v19,v2
    end
end)

# block kernel 53
# arguments: ##frontier#2037_stored#2076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_use_dense#2073 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2073, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_bc9c2e1909b94bfb8805dbf5643f7d60

# block kernel 54
# arguments: #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_use_dense#2073 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2073, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_ba474f2f85524c238da7c7ccf68409d3

# block kernel 55
# arguments: ##frontier#2037_use_dense#2073 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_56075536b0674489aef54378f75dd4e6

# block kernel 56
# arguments: #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#2050_stored#2122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2128 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #push_pull_condition#2128, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_800d42e4ca2c4f5e9bc63fbc9031fc8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v23 .= 0.0
        v23[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v22[] <= v23[])
        return v6,v7,v8,v9,v10,v11,v3,v12,v0,v5,v13,v14,v15,v24,v16,v17,v4,v18,v19,v20,v21
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#5127 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_b9d8b1a44dad481687dc01266624d4fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if !isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[Finch.follow(v34)],v1[v34,v33]),v2[v33])
                end
                v20[v33] |= v21[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v13,v14,v2,v15,v16,v0,v17,v18,v19
    end
end)

# block kernel 58
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_d717dceed4674f2dbbe58cc913bbe4be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[Finch.follow(v33)])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v14,v15,v2,v16,v1,v0,v17,v18,v19
    end
end)

# block kernel 59
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_nnz#2079 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2037_use_dense#2077 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2037_to_sparse#2078 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_to_sparse#2078, ##frontier#2037_use_dense#2077, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_2f8ad78ac1124573a44ab56fd26f5df2

# block kernel 60
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_use_dense#2077 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2077, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_754a281b6a6243bab1735c1570b74632

# block kernel 61
# arguments: #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#2050_stored#2130 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2135 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2136 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier_alt#2043, #frontier_in_dense#2045, #push_pull_condition#2136, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cada9f7c8b414e1585db609146e3f525(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v23 .= 0.0
        v23[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v22[] <= v23[])
        return v6,v7,v8,v9,v10,v11,v12,v3,v13,v0,v5,v14,v15,v24,v16,v17,v4,v18,v19,v20,v21
    end
end)

# block kernel 62
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#5416 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_9a811f4cb3fe467bb86ebb97548a51c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if !isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[Finch.follow(v34)],v1[v34,v33]),v2[v33])
                end
                if !isequal(v21[],false)
                    v20[v33] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v13,v14,v2,v15,v16,v0,v17,v18,v19
    end
end)

# block kernel 63
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_1aff26f6c23649b9b478e072f8250207(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    if !isequal(Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[Finch.follow(v33)]),false)
                        v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),v2[Finch.follow(v33)])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v14,v15,v2,v16,v1,v0,v17,v18,v19
    end
end)

# block kernel 64
# arguments: ##frontier#2037_stored#2080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_use_dense#2077 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2077, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_bc9c2e1909b94bfb8805dbf5643f7d60

# block kernel 65
# arguments: #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_use_dense#2077 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_use_dense#2077, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_ba474f2f85524c238da7c7ccf68409d3

# block kernel 66
# arguments: ##frontier#2037_use_dense#2077 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_56075536b0674489aef54378f75dd4e6

# block kernel 67
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#2048 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#2046 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2047 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_to_sparse#2047, #frontier_use_dense#2046, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
    Finch.@finch_kernel function kernel_4be6304301a7489f861342ae614a6558(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v35 = 1:v24
            v20[v35] <<Finch.initwrite(false)>>= v0[v35]
        end
        v21 .= 0
        for v36 = 1:v24
            v21[] += !isequal(v0[v36],false)
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > (0.1 * finch_size(v20,0)))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v20,v23,v22,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 68
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2046 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_use_dense#2046, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
    Finch.@finch_kernel function kernel_753d033452fc47369e0c73b4d5b300fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            if !isequal(v0[v33],false)
                v21[v33] <<Finch.initwrite(false)>>= v0[v33]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21,v18,v19,v20
    end
end)

# block kernel 69
# arguments: ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_5decee3989a848a9b6d1179564e164b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                v20[v32] <<Finch.initwrite(false)>>= v0[v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15,v16,v20,v17,v18,v19
    end
end)

# block kernel 70
# arguments: #frontier_stored#2049 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_use_dense#2046, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c3ac1d0f543f43328d34b888f0e5bc05(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v16,v17,v18,v1,v19,v20,v21
    end
end)

# block kernel 71
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2046 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_use_dense#2046, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_bc1ddeb5d75248089f006776755dcb3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21,v14,v15,v16,v17,v0,v18,v19,v20
    end
end)

# block kernel 72
# arguments: #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#2048 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#2046 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2047 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_to_sparse#2047, #frontier_use_dense#2046, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_1c59d14f8fa4481081a00978431f09a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v34)
        v20 .= false
        for v35 = 1:v24
            v20[v35] <<Finch.initwrite(false)>>= v0[v35]
        end
        v21 .= 0
        for v36 = 1:v34
            v21[] += !isequal(v20[v36],false)
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > (0.1 * finch_size(v20,0)))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v20,v23,v22,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 73
# arguments: #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2046 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_use_dense#2046, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
    Finch.@finch_kernel function kernel_dd718ec327df4609b55ff7ea8a37adfe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            if !isequal(v0[v33],false)
                v21[v33] <<Finch.initwrite(false)>>= v0[v33]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v21,v18,v19,v20
    end
end)

# block kernel 74
# arguments: #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_7b761bbeb345469bb5c49b1ce7008984(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                v20[v32] <<Finch.initwrite(false)>>= v0[v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v20,v17,v18,v19
    end
end)

# block kernel 75
# arguments: #frontier_stored#2049 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_use_dense#2046, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
# reuses kernel_c3ac1d0f543f43328d34b888f0e5bc05

# block kernel 76
# arguments: #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2046 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_use_dense#2046, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_e5fba71e83af4ff49cdafc059c9ceaa9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 77
# arguments: #frontier_use_dense#2046 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #frontier_use_dense#2046, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fcef1227256b4e0d99e8854b5c563b56(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v0,v16,v17,v18,v19,v20,v1,v21
    end
end)

# block kernel 78
# arguments: #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
    Finch.@finch_kernel function kernel_dacc5ae305154846af4553567577d106(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v34 = 1:v23
            v22[] |= v0[v34]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20,v22,v21
    end
end)

# block kernel 79
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2081_stored#2082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2087_stored#2088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2093_stored#2095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2100_stored#2102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2107_stored#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2114_stored#2116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2121_stored#2124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2129_stored#2132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2037_alt#2062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2081 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2043 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2045 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2081_stored#2082, ##G_T#2087_stored#2088, ##G_T#2093_stored#2095, ##G_T#2100_stored#2102, ##G_T#2107_stored#2109, ##G_T#2114_stored#2116, ##G_T#2121_stored#2124, ##G_T#2129_stored#2132, ##frontier#2037_alt#2062, ##frontier#2037_in_dense#2064, #G_T#2081, #G_stored#2083, #frontier#2037, #frontier_alt#2043, #frontier_in_dense#2045, #unvisited_alt#2050, #unvisited_in_dense#2052, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
    Finch.@finch_kernel function kernel_9aa4b45c871544ad851cffa518e8f2dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v34 = 1:v23
            v22[] |= v0[v34]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v0,v19,v20,v22,v21
    end
end)

# block kernel 80
# arguments: #unvisited_in_dense#2052 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2037_in_dense#2064 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#2061 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#2037_in_dense#2064, #unvisited_in_alt#2061, level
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
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))

function bfs(G, source)
    local _init_arg_2038, frontier, _init_arg_2039, level, _init_arg_2040, unvisited, level_idx, nonempty, _init_arg_2041, _frontier_2037, _init_arg_2044, _frontier_alt_2043, _frontier_in_dense_2045, _init_arg_2051, _unvisited_alt_2050, _unvisited_in_dense_2052, _init_arg_2063, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _unvisited_nnz_2055, _unvisited_use_dense_2053, _unvisited_to_sparse_2054, _unvisited_stored_2056, _push_pull_cost_2084, _push_pull_cost_2085, _push_pull_condition_2086, _short_circuit_2958, __frontier_2037_nnz_2067, __frontier_2037_use_dense_2065, __frontier_2037_to_sparse_2066, _push_pull_cost_2090, _push_pull_cost_2091, _push_pull_condition_2092, _short_circuit_3187, __frontier_2037_stored_2068, __unvisited_alt_2050_stored_2094, _push_pull_cost_2097, _push_pull_cost_2098, _push_pull_condition_2099, _short_circuit_3528, __frontier_2037_nnz_2071, __frontier_2037_use_dense_2069, __frontier_2037_to_sparse_2070, __unvisited_alt_2050_stored_2101, _push_pull_cost_2104, _push_pull_cost_2105, _push_pull_condition_2106, _short_circuit_3815, __frontier_2037_stored_2072, _unvisited_nnz_2059, _unvisited_use_dense_2057, _unvisited_to_sparse_2058, _unvisited_stored_2060, _frontier_stored_2108, _push_pull_cost_2111, _push_pull_cost_2112, _push_pull_condition_2113, _short_circuit_4497, __frontier_2037_nnz_2075, __frontier_2037_use_dense_2073, __frontier_2037_to_sparse_2074, _frontier_stored_2115, _push_pull_cost_2118, _push_pull_cost_2119, _push_pull_condition_2120, _short_circuit_4784, __frontier_2037_stored_2076, __unvisited_alt_2050_stored_2122, _frontier_stored_2123, _push_pull_cost_2126, _push_pull_cost_2127, _push_pull_condition_2128, _short_circuit_5127, __frontier_2037_nnz_2079, __frontier_2037_use_dense_2077, __frontier_2037_to_sparse_2078, __unvisited_alt_2050_stored_2130, _frontier_stored_2131, _push_pull_cost_2134, _push_pull_cost_2135, _push_pull_condition_2136, _short_circuit_5416, __frontier_2037_stored_2080, _frontier_nnz_2048, _frontier_use_dense_2046, _frontier_to_sparse_2047, _frontier_stored_2049, _unvisited_in_alt_2061
    glam_args = (G, source, )
    _init_arg_2038 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2038, G, source, ) = kernel_573a705b9e1d41f7b7c6d35f29c83246(G, source, _init_arg_2038)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2038[]))), Int(_init_arg_2038[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2038[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2038 = glam_release!(_init_arg_2038, glam_args)
    _init_arg_2039 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2039, G, frontier, ) = kernel_b939c137b2e74a5c8eb49873a756b031(frontier, source, G, _init_arg_2039)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_2039[]))), Int(_init_arg_2039[])))
    _init_arg_2039 = glam_release!(_init_arg_2039, glam_args)
    _init_arg_2040 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2040, G, frontier, level, ) = kernel_3c95302491114b1a9f21535364ab4be5(G, frontier, level, _init_arg_2040)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2040[]))), Int(_init_arg_2040[])))
    _init_arg_2040 = glam_release!(_init_arg_2040, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2041 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2041, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_76ba7853406c4a1392719f9c40fda6be(frontier, G, level, unvisited, level_idx, nonempty, _init_arg_2041, finch_size(frontier, 0))
    _frontier_2037 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2041[]))), Int(_init_arg_2041[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2041[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2041 = glam_release!(_init_arg_2041, glam_args)
    _init_arg_2044 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_2037, _init_arg_2044, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_5bc49bfd63ba488bbb323c2b366a921d(frontier, _frontier_2037, G, level, level_idx, nonempty, unvisited, _init_arg_2044)
    _frontier_alt_2043 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2044[]))), Int(_init_arg_2044[])))
    _init_arg_2044 = glam_release!(_init_arg_2044, glam_args)
    _frontier_in_dense_2045 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2051 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _init_arg_2051, G, frontier, level, level_idx, nonempty, ) = kernel_6d903628bb4a405f8c5254107c879826(unvisited, _frontier_2037, _frontier_alt_2043, G, frontier, level, level_idx, nonempty, _frontier_in_dense_2045, _init_arg_2051)
    unvisited = glam_release!(unvisited, glam_args)
    _unvisited_alt_2050 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2051[]))), Int(_init_arg_2051[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2051[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2051 = glam_release!(_init_arg_2051, glam_args)
    _unvisited_in_dense_2052 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2063 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_2043, _frontier_in_dense_2045, _init_arg_2063, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, nonempty, ) = kernel_65bf9e9238ea473eba2ade2cb34b4fc8(_frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, G, frontier, level, level_idx, nonempty, _unvisited_in_dense_2052, _init_arg_2063)
    _frontier_2037 = glam_release!(_frontier_2037, glam_args)
    __frontier_2037_alt_2062 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2063[]))), Int(_init_arg_2063[])))
    _init_arg_2063 = glam_release!(_init_arg_2063, glam_args)
    __frontier_2037_in_dense_2064 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, nonempty, ) = kernel_43a44ae49e1f4bae9109593aaef78220(__frontier_2037_alt_2062, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, nonempty, __frontier_2037_in_dense_2064)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
        _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
        nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_70d18982cb0244e68741983e2d94a515(level, frontier, level_idx, G, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, unvisited, _frontier_2037, nonempty, finch_size(level, 0), finch_size(frontier, 0), finch_size(G, 1), finch_size(_frontier_2037, 0))
        _G_T_2081 = glam_transpose(G, (1, 0,))
        _G_stored_2083 = glam_dimension_size(G, 1)
        __G_T_2081_stored_2082 = glam_dimension_size(_G_T_2081, 1)
        __G_T_2087_stored_2088 = glam_dimension_size(_G_T_2081, 1)
        __G_T_2093_stored_2095 = glam_dimension_size(_G_T_2081, 1)
        __G_T_2100_stored_2102 = glam_dimension_size(_G_T_2081, 1)
        __G_T_2107_stored_2109 = glam_dimension_size(_G_T_2081, 1)
        __G_T_2114_stored_2116 = glam_dimension_size(_G_T_2081, 1)
        __G_T_2121_stored_2124 = glam_dimension_size(_G_T_2081, 1)
        __G_T_2129_stored_2132 = glam_dimension_size(_G_T_2081, 1)
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_2045[]
                (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_8e6d2ba0fb0b4fc18bc5ffca09e198c1(level, _frontier_alt_2043, level_idx, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, unvisited, finch_size(_frontier_alt_2043, 0))
                if _unvisited_in_dense_2052[]
                    _unvisited_in_dense_2052 = glam_release!(_unvisited_in_dense_2052, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
                    _unvisited_nnz_2055 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_2053 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2054 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_to_sparse_2054, _unvisited_use_dense_2053, G, frontier, level, level_idx, unvisited, ) = kernel_5c68b24f7c3b4006baeb28b9fb61d8fd(level, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, G, frontier, level_idx, unvisited, _unvisited_nnz_2055, _unvisited_use_dense_2053, _unvisited_to_sparse_2054, finch_size(level, 0), finch_size(unvisited, 0))
                    _unvisited_nnz_2055 = glam_release!(_unvisited_nnz_2055, glam_args)
                    if _unvisited_to_sparse_2054[]
                        _unvisited_to_sparse_2054 = glam_release!(_unvisited_to_sparse_2054, glam_args)
                        _unvisited_alt_2050 = glam_release!(_unvisited_alt_2050, glam_args)
                        _unvisited_alt_2050 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_use_dense_2053, G, frontier, level, level_idx, unvisited, ) = kernel_2a1b32e57b5c4a9dbfcb4f2368ebd136(unvisited, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_use_dense_2053, G, frontier, level, level_idx, _unvisited_alt_2050, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2054 = glam_release!(_unvisited_to_sparse_2054, glam_args)
                    end
                else
                    _unvisited_in_dense_2052 = glam_release!(_unvisited_in_dense_2052, glam_args)
                    _unvisited_alt_2050 = glam_release!(_unvisited_alt_2050, glam_args)
                    _unvisited_alt_2050 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, G, frontier, level, level_idx, unvisited, ) = kernel_f2752c5635a947659b347c0636c8e79f(level, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, G, frontier, level_idx, unvisited, _unvisited_alt_2050, finch_size(level, 0))
                    _unvisited_stored_2056 = glam_dimension_size(_unvisited_alt_2050, 0)
                    _unvisited_use_dense_2053 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_use_dense_2053, G, frontier, level, level_idx, unvisited, ) = kernel_29bd121e2aa24dbea85326dd4633dc30(_unvisited_stored_2056, _unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2053)
                    _unvisited_stored_2056 = glam_release!(_unvisited_stored_2056, glam_args)
                    if _unvisited_use_dense_2053[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_unvisited_alt_2050, 0), ))
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_use_dense_2053, G, frontier, level, level_idx, unvisited, ) = kernel_50a18f0f8fb24ba3805b8e1dadd32c12(_unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_use_dense_2053, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_2050, 0))
                    end
                end
                _unvisited_in_dense_2052 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, _unvisited_use_dense_2053, G, frontier, level, level_idx, unvisited, ) = kernel_0c6b5718a0cd447caecfe6f48607110a(_unvisited_use_dense_2053, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2052)
                if _unvisited_use_dense_2053[]
                    _unvisited_use_dense_2053 = glam_release!(_unvisited_use_dense_2053, glam_args)
                    if __frontier_2037_in_dense_2064[]
                        __frontier_2037_in_dense_2064 = glam_release!(__frontier_2037_in_dense_2064, glam_args)
                        _push_pull_cost_2084 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2085 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2086 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _push_pull_condition_2086, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_e7f0411153b64c53868ef510077f4c18(_G_T_2081, unvisited, _frontier_alt_2043, __G_T_2081_stored_2082, G, _G_stored_2083, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _frontier_2037, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, frontier, level, level_idx, _push_pull_cost_2084, _push_pull_cost_2085, _push_pull_condition_2086)
                        __frontier_2037_alt_2062 = glam_release!(__frontier_2037_alt_2062, glam_args)
                        _push_pull_cost_2084 = glam_release!(_push_pull_cost_2084, glam_args)
                        _push_pull_cost_2085 = glam_release!(_push_pull_cost_2085, glam_args)
                        if _push_pull_condition_2086[]
                            _push_pull_condition_2086 = glam_release!(_push_pull_condition_2086, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_2081, 0), ))
                            _short_circuit_2958 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_78e0d4c1d5414c7e9525bafdac6e6c2f(_frontier_alt_2043, _G_T_2081, unvisited, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_stored_2083, _frontier_2037, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, __frontier_2037_alt_2062, _short_circuit_2958, finch_size(_frontier_alt_2043, 0), finch_size(_G_T_2081, 0))
                            _short_circuit_2958 = glam_release!(_short_circuit_2958, glam_args)
                        else
                            _push_pull_condition_2086 = glam_release!(_push_pull_condition_2086, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_13966d78db2c43888ce57dbd35c25d35(_frontier_alt_2043, G, unvisited, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, frontier, level, level_idx, __frontier_2037_alt_2062, finch_size(_frontier_alt_2043, 0), finch_size(G, 1))
                        end
                        __frontier_2037_nnz_2067 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_2037_use_dense_2065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2037_to_sparse_2066 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_to_sparse_2066, __frontier_2037_use_dense_2065, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_2f8ad78ac1124573a44ab56fd26f5df2(__frontier_2037_alt_2062, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_nnz_2067, __frontier_2037_use_dense_2065, __frontier_2037_to_sparse_2066, finch_size(__frontier_2037_alt_2062, 0))
                        __frontier_2037_nnz_2067 = glam_release!(__frontier_2037_nnz_2067, glam_args)
                        if __frontier_2037_to_sparse_2066[]
                            __frontier_2037_to_sparse_2066 = glam_release!(__frontier_2037_to_sparse_2066, glam_args)
                            _frontier_2037 = glam_release!(_frontier_2037, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2037_alt_2062, 0), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2065, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_754a281b6a6243bab1735c1570b74632(__frontier_2037_alt_2062, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_use_dense_2065, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, _frontier_2037, finch_size(__frontier_2037_alt_2062, 0))
                        else
                            __frontier_2037_to_sparse_2066 = glam_release!(__frontier_2037_to_sparse_2066, glam_args)
                        end
                    else
                        __frontier_2037_in_dense_2064 = glam_release!(__frontier_2037_in_dense_2064, glam_args)
                        _push_pull_cost_2090 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2091 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2092 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _push_pull_condition_2092, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_fa85f1299bea41529ed3f8fda770e13b(_G_T_2081, unvisited, _frontier_alt_2043, __G_T_2087_stored_2088, G, _G_stored_2083, __G_T_2081_stored_2082, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, frontier, level, level_idx, _push_pull_cost_2090, _push_pull_cost_2091, _push_pull_condition_2092)
                        _frontier_2037 = glam_release!(_frontier_2037, glam_args)
                        _push_pull_cost_2090 = glam_release!(_push_pull_cost_2090, glam_args)
                        _push_pull_cost_2091 = glam_release!(_push_pull_cost_2091, glam_args)
                        if _push_pull_condition_2092[]
                            _push_pull_condition_2092 = glam_release!(_push_pull_condition_2092, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2081, 0), ))
                            _short_circuit_3187 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_1b88893fcb0c4a09981f25fc1f6f20d2(_frontier_alt_2043, _G_T_2081, unvisited, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_stored_2083, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, _frontier_2037, _short_circuit_3187, finch_size(_frontier_alt_2043, 0), finch_size(_G_T_2081, 0))
                            _short_circuit_3187 = glam_release!(_short_circuit_3187, glam_args)
                        else
                            _push_pull_condition_2092 = glam_release!(_push_pull_condition_2092, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_15be41ef9e344b348b150bb655f5d23a(_frontier_alt_2043, G, unvisited, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, frontier, level, level_idx, _frontier_2037, finch_size(_frontier_alt_2043, 0), finch_size(G, 1))
                        end
                        __frontier_2037_stored_2068 = glam_dimension_size(_frontier_2037, 0)
                        __frontier_2037_use_dense_2065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2065, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_bc9c2e1909b94bfb8805dbf5643f7d60(__frontier_2037_stored_2068, _frontier_2037, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_use_dense_2065)
                        __frontier_2037_stored_2068 = glam_release!(__frontier_2037_stored_2068, glam_args)
                        if __frontier_2037_use_dense_2065[]
                            __frontier_2037_alt_2062 = glam_release!(__frontier_2037_alt_2062, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_2037, 0), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2065, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_ba474f2f85524c238da7c7ccf68409d3(_frontier_2037, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_use_dense_2065, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_alt_2062, finch_size(_frontier_2037, 0))
                        end
                    end
                    __frontier_2037_in_dense_2064 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_56075536b0674489aef54378f75dd4e6(__frontier_2037_use_dense_2065, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_in_dense_2064)
                    __frontier_2037_use_dense_2065 = glam_release!(__frontier_2037_use_dense_2065, glam_args)
                else
                    _unvisited_use_dense_2053 = glam_release!(_unvisited_use_dense_2053, glam_args)
                    if __frontier_2037_in_dense_2064[]
                        __frontier_2037_in_dense_2064 = glam_release!(__frontier_2037_in_dense_2064, glam_args)
                        __unvisited_alt_2050_stored_2094 = glam_dimension_size(_unvisited_alt_2050, 0)
                        __frontier_2037_alt_2062 = glam_release!(__frontier_2037_alt_2062, glam_args)
                        _push_pull_cost_2097 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2098 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2099 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _push_pull_condition_2099, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_bacdf0acc1764be9816adc9378234f02(_G_T_2081, __unvisited_alt_2050_stored_2094, _frontier_alt_2043, __G_T_2093_stored_2095, G, _G_stored_2083, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _frontier_2037, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, frontier, level, level_idx, unvisited, _push_pull_cost_2097, _push_pull_cost_2098, _push_pull_condition_2099)
                        __unvisited_alt_2050_stored_2094 = glam_release!(__unvisited_alt_2050_stored_2094, glam_args)
                        _push_pull_cost_2097 = glam_release!(_push_pull_cost_2097, glam_args)
                        _push_pull_cost_2098 = glam_release!(_push_pull_cost_2098, glam_args)
                        if _push_pull_condition_2099[]
                            _push_pull_condition_2099 = glam_release!(_push_pull_condition_2099, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_2081, 0), ))
                            _short_circuit_3528 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_c4773e4438514a4f83bb17ebc609c713(_frontier_alt_2043, _G_T_2081, _unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_stored_2083, _frontier_2037, _frontier_in_dense_2045, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_alt_2062, _short_circuit_3528, finch_size(_frontier_alt_2043, 0), finch_size(_G_T_2081, 0))
                            _short_circuit_3528 = glam_release!(_short_circuit_3528, glam_args)
                        else
                            _push_pull_condition_2099 = glam_release!(_push_pull_condition_2099, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_d478363a079e44619dd156aab2df37d4(_frontier_alt_2043, G, _unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_in_dense_2045, _unvisited_in_dense_2052, frontier, level, level_idx, unvisited, __frontier_2037_alt_2062, finch_size(_frontier_alt_2043, 0), finch_size(G, 1))
                        end
                        __frontier_2037_nnz_2071 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_2037_use_dense_2069 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2037_to_sparse_2070 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_to_sparse_2070, __frontier_2037_use_dense_2069, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_2f8ad78ac1124573a44ab56fd26f5df2(__frontier_2037_alt_2062, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_nnz_2071, __frontier_2037_use_dense_2069, __frontier_2037_to_sparse_2070, finch_size(__frontier_2037_alt_2062, 0))
                        __frontier_2037_nnz_2071 = glam_release!(__frontier_2037_nnz_2071, glam_args)
                        if __frontier_2037_to_sparse_2070[]
                            __frontier_2037_to_sparse_2070 = glam_release!(__frontier_2037_to_sparse_2070, glam_args)
                            _frontier_2037 = glam_release!(_frontier_2037, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2037_alt_2062, 0), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2069, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_754a281b6a6243bab1735c1570b74632(__frontier_2037_alt_2062, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_use_dense_2069, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, _frontier_2037, finch_size(__frontier_2037_alt_2062, 0))
                        else
                            __frontier_2037_to_sparse_2070 = glam_release!(__frontier_2037_to_sparse_2070, glam_args)
                        end
                    else
                        __frontier_2037_in_dense_2064 = glam_release!(__frontier_2037_in_dense_2064, glam_args)
                        __unvisited_alt_2050_stored_2101 = glam_dimension_size(_unvisited_alt_2050, 0)
                        _frontier_2037 = glam_release!(_frontier_2037, glam_args)
                        _push_pull_cost_2104 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2105 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2106 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _push_pull_condition_2106, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_901dda704412444c8fe2fc5d569af51d(_G_T_2081, __unvisited_alt_2050_stored_2101, _frontier_alt_2043, __G_T_2100_stored_2102, G, _G_stored_2083, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, frontier, level, level_idx, unvisited, _push_pull_cost_2104, _push_pull_cost_2105, _push_pull_condition_2106)
                        __unvisited_alt_2050_stored_2101 = glam_release!(__unvisited_alt_2050_stored_2101, glam_args)
                        _push_pull_cost_2104 = glam_release!(_push_pull_cost_2104, glam_args)
                        _push_pull_cost_2105 = glam_release!(_push_pull_cost_2105, glam_args)
                        if _push_pull_condition_2106[]
                            _push_pull_condition_2106 = glam_release!(_push_pull_condition_2106, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2081, 0), ))
                            _short_circuit_3815 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_3464181116cf42cab95b9df7914e7fcb(_frontier_alt_2043, _G_T_2081, _unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_stored_2083, _frontier_in_dense_2045, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, _frontier_2037, _short_circuit_3815, finch_size(_frontier_alt_2043, 0), finch_size(_G_T_2081, 0))
                            _short_circuit_3815 = glam_release!(_short_circuit_3815, glam_args)
                        else
                            _push_pull_condition_2106 = glam_release!(_push_pull_condition_2106, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_44f5b7a4d04745f3aec239444e80434e(_frontier_alt_2043, G, _unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_in_dense_2045, _unvisited_in_dense_2052, frontier, level, level_idx, unvisited, _frontier_2037, finch_size(_frontier_alt_2043, 0), finch_size(G, 1))
                        end
                        __frontier_2037_stored_2072 = glam_dimension_size(_frontier_2037, 0)
                        __frontier_2037_use_dense_2069 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2069, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_bc9c2e1909b94bfb8805dbf5643f7d60(__frontier_2037_stored_2072, _frontier_2037, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_use_dense_2069)
                        __frontier_2037_stored_2072 = glam_release!(__frontier_2037_stored_2072, glam_args)
                        if __frontier_2037_use_dense_2069[]
                            __frontier_2037_alt_2062 = glam_release!(__frontier_2037_alt_2062, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_2037, 0), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2069, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_ba474f2f85524c238da7c7ccf68409d3(_frontier_2037, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_use_dense_2069, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_alt_2062, finch_size(_frontier_2037, 0))
                        end
                    end
                    __frontier_2037_in_dense_2064 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_56075536b0674489aef54378f75dd4e6(__frontier_2037_use_dense_2069, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_in_dense_2064)
                    __frontier_2037_use_dense_2069 = glam_release!(__frontier_2037_use_dense_2069, glam_args)
                end
            else
                (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_c6731971ae414646b0693ef8622adc94(level, frontier, level_idx, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, unvisited, finch_size(frontier, 0))
                if _unvisited_in_dense_2052[]
                    _unvisited_in_dense_2052 = glam_release!(_unvisited_in_dense_2052, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
                    _unvisited_nnz_2059 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_2057 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2058 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_to_sparse_2058, _unvisited_use_dense_2057, G, frontier, level, level_idx, unvisited, ) = kernel_5c68b24f7c3b4006baeb28b9fb61d8fd(level, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, G, frontier, level_idx, unvisited, _unvisited_nnz_2059, _unvisited_use_dense_2057, _unvisited_to_sparse_2058, finch_size(level, 0), finch_size(unvisited, 0))
                    _unvisited_nnz_2059 = glam_release!(_unvisited_nnz_2059, glam_args)
                    if _unvisited_to_sparse_2058[]
                        _unvisited_to_sparse_2058 = glam_release!(_unvisited_to_sparse_2058, glam_args)
                        _unvisited_alt_2050 = glam_release!(_unvisited_alt_2050, glam_args)
                        _unvisited_alt_2050 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_use_dense_2057, G, frontier, level, level_idx, unvisited, ) = kernel_2a1b32e57b5c4a9dbfcb4f2368ebd136(unvisited, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_use_dense_2057, G, frontier, level, level_idx, _unvisited_alt_2050, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2058 = glam_release!(_unvisited_to_sparse_2058, glam_args)
                    end
                else
                    _unvisited_in_dense_2052 = glam_release!(_unvisited_in_dense_2052, glam_args)
                    _unvisited_alt_2050 = glam_release!(_unvisited_alt_2050, glam_args)
                    _unvisited_alt_2050 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, G, frontier, level, level_idx, unvisited, ) = kernel_f2752c5635a947659b347c0636c8e79f(level, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, G, frontier, level_idx, unvisited, _unvisited_alt_2050, finch_size(level, 0))
                    _unvisited_stored_2060 = glam_dimension_size(_unvisited_alt_2050, 0)
                    _unvisited_use_dense_2057 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_use_dense_2057, G, frontier, level, level_idx, unvisited, ) = kernel_29bd121e2aa24dbea85326dd4633dc30(_unvisited_stored_2060, _unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2057)
                    _unvisited_stored_2060 = glam_release!(_unvisited_stored_2060, glam_args)
                    if _unvisited_use_dense_2057[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_unvisited_alt_2050, 0), ))
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_use_dense_2057, G, frontier, level, level_idx, unvisited, ) = kernel_50a18f0f8fb24ba3805b8e1dadd32c12(_unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_use_dense_2057, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_2050, 0))
                    end
                end
                _unvisited_in_dense_2052 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, _unvisited_use_dense_2057, G, frontier, level, level_idx, unvisited, ) = kernel_0c6b5718a0cd447caecfe6f48607110a(_unvisited_use_dense_2057, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2052)
                if _unvisited_use_dense_2057[]
                    _unvisited_use_dense_2057 = glam_release!(_unvisited_use_dense_2057, glam_args)
                    if __frontier_2037_in_dense_2064[]
                        __frontier_2037_in_dense_2064 = glam_release!(__frontier_2037_in_dense_2064, glam_args)
                        _frontier_stored_2108 = glam_dimension_size(frontier, 0)
                        __frontier_2037_alt_2062 = glam_release!(__frontier_2037_alt_2062, glam_args)
                        _push_pull_cost_2111 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2112 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2113 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _push_pull_condition_2113, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_a1d0cf71fec14aa190dbf453073e6385(_G_T_2081, unvisited, _frontier_stored_2108, __G_T_2107_stored_2109, G, _G_stored_2083, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, frontier, level, level_idx, _push_pull_cost_2111, _push_pull_cost_2112, _push_pull_condition_2113)
                        _frontier_stored_2108 = glam_release!(_frontier_stored_2108, glam_args)
                        _push_pull_cost_2111 = glam_release!(_push_pull_cost_2111, glam_args)
                        _push_pull_cost_2112 = glam_release!(_push_pull_cost_2112, glam_args)
                        if _push_pull_condition_2113[]
                            _push_pull_condition_2113 = glam_release!(_push_pull_condition_2113, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_2081, 0), ))
                            _short_circuit_4497 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_bb4e190181bc4522ac3ec0b5a8f0f68c(frontier, _G_T_2081, unvisited, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, level, level_idx, __frontier_2037_alt_2062, _short_circuit_4497, finch_size(frontier, 0), finch_size(_G_T_2081, 0))
                            _short_circuit_4497 = glam_release!(_short_circuit_4497, glam_args)
                        else
                            _push_pull_condition_2113 = glam_release!(_push_pull_condition_2113, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_0f4e9b0bf84a49adba837bd8a4967859(frontier, G, unvisited, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, level, level_idx, __frontier_2037_alt_2062, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_2037_nnz_2075 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_2037_use_dense_2073 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2037_to_sparse_2074 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_to_sparse_2074, __frontier_2037_use_dense_2073, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_2f8ad78ac1124573a44ab56fd26f5df2(__frontier_2037_alt_2062, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_nnz_2075, __frontier_2037_use_dense_2073, __frontier_2037_to_sparse_2074, finch_size(__frontier_2037_alt_2062, 0))
                        __frontier_2037_nnz_2075 = glam_release!(__frontier_2037_nnz_2075, glam_args)
                        if __frontier_2037_to_sparse_2074[]
                            __frontier_2037_to_sparse_2074 = glam_release!(__frontier_2037_to_sparse_2074, glam_args)
                            _frontier_2037 = glam_release!(_frontier_2037, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2037_alt_2062, 0), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2073, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_754a281b6a6243bab1735c1570b74632(__frontier_2037_alt_2062, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_use_dense_2073, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, _frontier_2037, finch_size(__frontier_2037_alt_2062, 0))
                        else
                            __frontier_2037_to_sparse_2074 = glam_release!(__frontier_2037_to_sparse_2074, glam_args)
                        end
                    else
                        __frontier_2037_in_dense_2064 = glam_release!(__frontier_2037_in_dense_2064, glam_args)
                        _frontier_stored_2115 = glam_dimension_size(frontier, 0)
                        _frontier_2037 = glam_release!(_frontier_2037, glam_args)
                        _push_pull_cost_2118 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2119 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2120 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _push_pull_condition_2120, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_7b10f5d73ee745129e0e954422603ec9(_G_T_2081, unvisited, _frontier_stored_2115, __G_T_2114_stored_2116, G, _G_stored_2083, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, frontier, level, level_idx, _push_pull_cost_2118, _push_pull_cost_2119, _push_pull_condition_2120)
                        _frontier_stored_2115 = glam_release!(_frontier_stored_2115, glam_args)
                        _push_pull_cost_2118 = glam_release!(_push_pull_cost_2118, glam_args)
                        _push_pull_cost_2119 = glam_release!(_push_pull_cost_2119, glam_args)
                        if _push_pull_condition_2120[]
                            _push_pull_condition_2120 = glam_release!(_push_pull_condition_2120, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2081, 0), ))
                            _short_circuit_4784 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_8750a8f017cd49fe98d5444513c2e328(frontier, _G_T_2081, unvisited, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, level, level_idx, _frontier_2037, _short_circuit_4784, finch_size(frontier, 0), finch_size(_G_T_2081, 0))
                            _short_circuit_4784 = glam_release!(_short_circuit_4784, glam_args)
                        else
                            _push_pull_condition_2120 = glam_release!(_push_pull_condition_2120, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_8f4564291c664146af67a4a8edf2db5a(frontier, G, unvisited, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, level, level_idx, _frontier_2037, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_2037_stored_2076 = glam_dimension_size(_frontier_2037, 0)
                        __frontier_2037_use_dense_2073 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2073, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_bc9c2e1909b94bfb8805dbf5643f7d60(__frontier_2037_stored_2076, _frontier_2037, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_use_dense_2073)
                        __frontier_2037_stored_2076 = glam_release!(__frontier_2037_stored_2076, glam_args)
                        if __frontier_2037_use_dense_2073[]
                            __frontier_2037_alt_2062 = glam_release!(__frontier_2037_alt_2062, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_2037, 0), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2073, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_ba474f2f85524c238da7c7ccf68409d3(_frontier_2037, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_use_dense_2073, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_alt_2062, finch_size(_frontier_2037, 0))
                        end
                    end
                    __frontier_2037_in_dense_2064 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_56075536b0674489aef54378f75dd4e6(__frontier_2037_use_dense_2073, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_in_dense_2064)
                    __frontier_2037_use_dense_2073 = glam_release!(__frontier_2037_use_dense_2073, glam_args)
                else
                    _unvisited_use_dense_2057 = glam_release!(_unvisited_use_dense_2057, glam_args)
                    if __frontier_2037_in_dense_2064[]
                        __frontier_2037_in_dense_2064 = glam_release!(__frontier_2037_in_dense_2064, glam_args)
                        __unvisited_alt_2050_stored_2122 = glam_dimension_size(_unvisited_alt_2050, 0)
                        __frontier_2037_alt_2062 = glam_release!(__frontier_2037_alt_2062, glam_args)
                        _frontier_stored_2123 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_2126 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2127 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2128 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _push_pull_condition_2128, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_800d42e4ca2c4f5e9bc63fbc9031fc8b(_G_T_2081, __unvisited_alt_2050_stored_2122, _frontier_stored_2123, __G_T_2121_stored_2124, G, _G_stored_2083, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2129_stored_2132, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, frontier, level, level_idx, unvisited, _push_pull_cost_2126, _push_pull_cost_2127, _push_pull_condition_2128)
                        __unvisited_alt_2050_stored_2122 = glam_release!(__unvisited_alt_2050_stored_2122, glam_args)
                        _frontier_stored_2123 = glam_release!(_frontier_stored_2123, glam_args)
                        _push_pull_cost_2126 = glam_release!(_push_pull_cost_2126, glam_args)
                        _push_pull_cost_2127 = glam_release!(_push_pull_cost_2127, glam_args)
                        if _push_pull_condition_2128[]
                            _push_pull_condition_2128 = glam_release!(_push_pull_condition_2128, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_2081, 0), ))
                            _short_circuit_5127 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_b9d8b1a44dad481687dc01266624d4fa(frontier, _G_T_2081, _unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_in_dense_2052, G, level, level_idx, unvisited, __frontier_2037_alt_2062, _short_circuit_5127, finch_size(frontier, 0), finch_size(_G_T_2081, 0))
                            _short_circuit_5127 = glam_release!(_short_circuit_5127, glam_args)
                        else
                            _push_pull_condition_2128 = glam_release!(_push_pull_condition_2128, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_d717dceed4674f2dbbe58cc913bbe4be(frontier, G, _unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_in_dense_2052, level, level_idx, unvisited, __frontier_2037_alt_2062, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_2037_nnz_2079 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_2037_use_dense_2077 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2037_to_sparse_2078 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_to_sparse_2078, __frontier_2037_use_dense_2077, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_2f8ad78ac1124573a44ab56fd26f5df2(__frontier_2037_alt_2062, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_nnz_2079, __frontier_2037_use_dense_2077, __frontier_2037_to_sparse_2078, finch_size(__frontier_2037_alt_2062, 0))
                        __frontier_2037_nnz_2079 = glam_release!(__frontier_2037_nnz_2079, glam_args)
                        if __frontier_2037_to_sparse_2078[]
                            __frontier_2037_to_sparse_2078 = glam_release!(__frontier_2037_to_sparse_2078, glam_args)
                            _frontier_2037 = glam_release!(_frontier_2037, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2037_alt_2062, 0), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2077, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_754a281b6a6243bab1735c1570b74632(__frontier_2037_alt_2062, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_use_dense_2077, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, _frontier_2037, finch_size(__frontier_2037_alt_2062, 0))
                        else
                            __frontier_2037_to_sparse_2078 = glam_release!(__frontier_2037_to_sparse_2078, glam_args)
                        end
                    else
                        __frontier_2037_in_dense_2064 = glam_release!(__frontier_2037_in_dense_2064, glam_args)
                        __unvisited_alt_2050_stored_2130 = glam_dimension_size(_unvisited_alt_2050, 0)
                        _frontier_2037 = glam_release!(_frontier_2037, glam_args)
                        _frontier_stored_2131 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_2134 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2135 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2136 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _push_pull_condition_2136, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_cada9f7c8b414e1585db609146e3f525(_G_T_2081, __unvisited_alt_2050_stored_2130, _frontier_stored_2131, __G_T_2129_stored_2132, G, _G_stored_2083, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __frontier_2037_alt_2062, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, frontier, level, level_idx, unvisited, _push_pull_cost_2134, _push_pull_cost_2135, _push_pull_condition_2136)
                        __unvisited_alt_2050_stored_2130 = glam_release!(__unvisited_alt_2050_stored_2130, glam_args)
                        _frontier_stored_2131 = glam_release!(_frontier_stored_2131, glam_args)
                        _push_pull_cost_2134 = glam_release!(_push_pull_cost_2134, glam_args)
                        _push_pull_cost_2135 = glam_release!(_push_pull_cost_2135, glam_args)
                        if _push_pull_condition_2136[]
                            _push_pull_condition_2136 = glam_release!(_push_pull_condition_2136, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2081, 0), ))
                            _short_circuit_5416 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_9a811f4cb3fe467bb86ebb97548a51c5(frontier, _G_T_2081, _unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_in_dense_2052, G, level, level_idx, unvisited, _frontier_2037, _short_circuit_5416, finch_size(frontier, 0), finch_size(_G_T_2081, 0))
                            _short_circuit_5416 = glam_release!(_short_circuit_5416, glam_args)
                        else
                            _push_pull_condition_2136 = glam_release!(_push_pull_condition_2136, glam_args)
                            _frontier_2037 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_1aff26f6c23649b9b478e072f8250207(frontier, G, _unvisited_alt_2050, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_in_dense_2052, level, level_idx, unvisited, _frontier_2037, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_2037_stored_2080 = glam_dimension_size(_frontier_2037, 0)
                        __frontier_2037_use_dense_2077 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2077, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_bc9c2e1909b94bfb8805dbf5643f7d60(__frontier_2037_stored_2080, _frontier_2037, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_use_dense_2077)
                        __frontier_2037_stored_2080 = glam_release!(__frontier_2037_stored_2080, glam_args)
                        if __frontier_2037_use_dense_2077[]
                            __frontier_2037_alt_2062 = glam_release!(__frontier_2037_alt_2062, glam_args)
                            __frontier_2037_alt_2062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_2037, 0), ))
                            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_use_dense_2077, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_ba474f2f85524c238da7c7ccf68409d3(_frontier_2037, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_use_dense_2077, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_alt_2062, finch_size(_frontier_2037, 0))
                        end
                    end
                    __frontier_2037_in_dense_2064 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_56075536b0674489aef54378f75dd4e6(__frontier_2037_use_dense_2077, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, __frontier_2037_in_dense_2064)
                    __frontier_2037_use_dense_2077 = glam_release!(__frontier_2037_use_dense_2077, glam_args)
                end
            end
            if __frontier_2037_in_dense_2064[]
                if _frontier_in_dense_2045[]
                    _frontier_in_dense_2045 = glam_release!(_frontier_in_dense_2045, glam_args)
                    _frontier_alt_2043 = glam_release!(_frontier_alt_2043, glam_args)
                    _frontier_alt_2043 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_2037_alt_2062, 0), ))
                    _frontier_nnz_2048 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_2046 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _frontier_to_sparse_2047 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_to_sparse_2047, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_4be6304301a7489f861342ae614a6558(__frontier_2037_alt_2062, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, _frontier_alt_2043, _frontier_nnz_2048, _frontier_use_dense_2046, _frontier_to_sparse_2047, finch_size(__frontier_2037_alt_2062, 0))
                    _frontier_nnz_2048 = glam_release!(_frontier_nnz_2048, glam_args)
                    if _frontier_to_sparse_2047[]
                        _frontier_to_sparse_2047 = glam_release!(_frontier_to_sparse_2047, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2037_alt_2062, 0), ))
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_753d033452fc47369e0c73b4d5b300fe(__frontier_2037_alt_2062, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2037_alt_2062, 0))
                    else
                        _frontier_to_sparse_2047 = glam_release!(_frontier_to_sparse_2047, glam_args)
                    end
                else
                    _frontier_in_dense_2045 = glam_release!(_frontier_in_dense_2045, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2037_alt_2062, 0), ))
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_5decee3989a848a9b6d1179564e164b6(__frontier_2037_alt_2062, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _unvisited_alt_2050, _unvisited_in_dense_2052, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2037_alt_2062, 0))
                    _frontier_stored_2049 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_2046 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_c3ac1d0f543f43328d34b888f0e5bc05(_frontier_stored_2049, frontier, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _unvisited_alt_2050, _unvisited_in_dense_2052, G, level, level_idx, unvisited, _frontier_use_dense_2046)
                    _frontier_stored_2049 = glam_release!(_frontier_stored_2049, glam_args)
                    if _frontier_use_dense_2046[]
                        _frontier_alt_2043 = glam_release!(_frontier_alt_2043, glam_args)
                        _frontier_alt_2043 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_bc1ddeb5d75248089f006776755dcb3b(frontier, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, level, level_idx, unvisited, _frontier_alt_2043, finch_size(frontier, 0))
                    end
                end
            else
                if _frontier_in_dense_2045[]
                    _frontier_in_dense_2045 = glam_release!(_frontier_in_dense_2045, glam_args)
                    _frontier_alt_2043 = glam_release!(_frontier_alt_2043, glam_args)
                    _frontier_alt_2043 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_2037, 0), ))
                    _frontier_nnz_2048 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_2046 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _frontier_to_sparse_2047 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_to_sparse_2047, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_1c59d14f8fa4481081a00978431f09a5(_frontier_2037, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, _frontier_alt_2043, _frontier_nnz_2048, _frontier_use_dense_2046, _frontier_to_sparse_2047, finch_size(_frontier_2037, 0), finch_size(_frontier_alt_2043, 0))
                    _frontier_nnz_2048 = glam_release!(_frontier_nnz_2048, glam_args)
                    if _frontier_to_sparse_2047[]
                        _frontier_to_sparse_2047 = glam_release!(_frontier_to_sparse_2047, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_2043, 0), ))
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_dd718ec327df4609b55ff7ea8a37adfe(_frontier_alt_2043, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_2043, 0))
                    else
                        _frontier_to_sparse_2047 = glam_release!(_frontier_to_sparse_2047, glam_args)
                    end
                else
                    _frontier_in_dense_2045 = glam_release!(_frontier_in_dense_2045, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_2037, 0), ))
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_7b761bbeb345469bb5c49b1ce7008984(_frontier_2037, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_alt_2043, _unvisited_alt_2050, _unvisited_in_dense_2052, G, level, level_idx, unvisited, frontier, finch_size(_frontier_2037, 0))
                    _frontier_stored_2049 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_2046 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_c3ac1d0f543f43328d34b888f0e5bc05(_frontier_stored_2049, frontier, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _unvisited_alt_2050, _unvisited_in_dense_2052, G, level, level_idx, unvisited, _frontier_use_dense_2046)
                    _frontier_stored_2049 = glam_release!(_frontier_stored_2049, glam_args)
                    if _frontier_use_dense_2046[]
                        _frontier_alt_2043 = glam_release!(_frontier_alt_2043, glam_args)
                        _frontier_alt_2043 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_2037, 0), ))
                        (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_e5fba71e83af4ff49cdafc059c9ceaa9(_frontier_2037, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, _frontier_alt_2043, finch_size(_frontier_2037, 0))
                    end
                end
            end
            _frontier_in_dense_2045 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _frontier_use_dense_2046, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, ) = kernel_fcef1227256b4e0d99e8854b5c563b56(_frontier_use_dense_2046, level_idx, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, unvisited, _frontier_in_dense_2045)
            if _frontier_use_dense_2046[]
                _frontier_use_dense_2046 = glam_release!(_frontier_use_dense_2046, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_dacc5ae305154846af4553567577d106(_frontier_alt_2043, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, unvisited, nonempty, finch_size(_frontier_alt_2043, 0))
            else
                _frontier_use_dense_2046 = glam_release!(_frontier_use_dense_2046, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_9aa4b45c871544ad851cffa518e8f2dd(frontier, __G_T_2081_stored_2082, __G_T_2087_stored_2088, __G_T_2093_stored_2095, __G_T_2100_stored_2102, __G_T_2107_stored_2109, __G_T_2114_stored_2116, __G_T_2121_stored_2124, __G_T_2129_stored_2132, __frontier_2037_alt_2062, __frontier_2037_in_dense_2064, _G_T_2081, _G_stored_2083, _frontier_2037, _frontier_alt_2043, _frontier_in_dense_2045, _unvisited_alt_2050, _unvisited_in_dense_2052, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_2037_alt_2062 = glam_release!(__frontier_2037_alt_2062, glam_args)
    _frontier_2037 = glam_release!(_frontier_2037, glam_args)
    _frontier_alt_2043 = glam_release!(_frontier_alt_2043, glam_args)
    _unvisited_alt_2050 = glam_release!(_unvisited_alt_2050, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_2045[]
        _frontier_in_dense_2045 = glam_release!(_frontier_in_dense_2045, glam_args)
    else
        _frontier_in_dense_2045 = glam_release!(_frontier_in_dense_2045, glam_args)
    end
    _unvisited_in_alt_2061 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_2037_in_dense_2064, _unvisited_in_alt_2061, level, ) = kernel_f168a35e49c64d4facdc32b0d7ad2c3f(_unvisited_in_dense_2052, __frontier_2037_in_dense_2064, level, _unvisited_in_alt_2061)
    _unvisited_in_dense_2052 = glam_release!(_unvisited_in_dense_2052, glam_args)
    if _unvisited_in_alt_2061[]
        _unvisited_in_alt_2061 = glam_release!(_unvisited_in_alt_2061, glam_args)
    else
        _unvisited_in_alt_2061 = glam_release!(_unvisited_in_alt_2061, glam_args)
    end
    if __frontier_2037_in_dense_2064[]
        __frontier_2037_in_dense_2064 = glam_release!(__frontier_2037_in_dense_2064, glam_args)
    else
        __frontier_2037_in_dense_2064 = glam_release!(__frontier_2037_in_dense_2064, glam_args)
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
