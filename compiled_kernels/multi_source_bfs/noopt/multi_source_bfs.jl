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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#6395 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6396 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6395, #init_arg#6396, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_0c817eaedc514a3db732d551421e3226(v0,v1,v2,v3)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#6397 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6398 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6397, #init_arg#6398, G, S, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_36843bad26144a0cad3a074f4b68c70d(v0,v1,v2,v3,v4)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v1,0)
        return v3,v4,v1,v0,v2
    end
end)

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#6399 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6400 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6399, #init_arg#6400, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = 1
        v10 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_eeaad7a6624949668a9ca7e1172e8cb7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v17,v18)
        v4 .= false
        for v19 = 1:v9
            for v20 = 1:v10
                if !isequal(v0[v20,v19],false)
                    v4[v20,v19] <<Finch.initwrite(false)>>= v0[v20,v19]
                end
            end
        end
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        for v21 = 1:v17
            for v22 = 1:v18
                v6[] |= v4[v22,v21]
            end
        end
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v4,0)
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v4,1)
        return v7,v8,v1,v4,v2,v5,v6,v3
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#6403 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6404 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#6392, #init_arg#6403, #init_arg#6404, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_114904b161504abb8303b66bc069d8d1(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v7,v8,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 4
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#6411 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6412 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #init_arg#6411, #init_arg#6412, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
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
    Finch.@finch_kernel function kernel_40d2632bf01f4d5d91e69a0200fc266d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= false
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v8,v9,v10,v3,v4,v5,v6,v7
    end
end)

# block kernel 5
# arguments: #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#6424 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6425 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#6402, #frontier_in_dense#6405, #init_arg#6424, #init_arg#6425, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_3b6785006dae451fb977890652be1a54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v10,v11,v3,v9,v4,v5,v6,v7,v8
    end
end)

# block kernel 6
# arguments: ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c753426ce125401e80c289d6e130d5bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 7
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
        v18 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_ac98cb38bf694a45922456505f9b10dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v27,v28)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] |= (v1[v30,v29] * v2[])
            end
        end
        v10 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                v10[v32,v31] <<Finch.initwrite(false)>>= isequal(v0[v32,v31],0)
            end
        end
        v11 .= false
        for v33 = 1:v15
            for v34 = 1:v16
                if !isequal(v1[v34,v33],false)
                    for v35 = 1:v18
                        if !isequal(Finch.and(Finch.and(v1[v34,v33],v3[v35,v34]),v10[v35,v33]),false)
                            v11[v35,v33] |= Finch.and(Finch.and(v1[v34,v33],v3[v35,v34]),v10[v35,v33])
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
        return v4,v5,v11,v6,v7,v8,v9,v3,v1,v0,v2,v12,v10
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_af95f98747e14497b2c5e497ab8b83ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= (v1[v29,v28] * v2[])
            end
        end
        return v3,v4,v5,v1,v6,v7,v8,v9,v10,v0,v2,v11
    end
end)

# block kernel 9
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz#6416 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#6414 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#6415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_to_sparse#6415, #unvisited_use_dense#6414, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_a26c95f681f6403a91c23efd67ada68b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                v10[v31,v30] <<Finch.initwrite(false)>>= isequal(v0[v31,v30],0)
            end
        end
        v11 .= 0
        for v32 = 1:v28
            for v33 = 1:v29
                v11[] += !isequal(v10[v33,v32],false)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.01 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v1,v2,v3,v4,v5,v6,v13,v12,v7,v8,v0,v9,v10
    end
end)

# block kernel 10
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#6414 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_use_dense#6414, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_ea39df0e059a4fd88630d3938a8d7448(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],false)
                    v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
                end
            end
        end
        return v1,v2,v3,v4,v5,v11,v6,v7,v8,v9,v10,v0
    end
end)

# block kernel 11
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_2d17bac541d5407abbb088be13e75eea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(isequal(v0[v28,v27],0),false)
                    v10[v28,v27] <<Finch.initwrite(false)>>= isequal(v0[v28,v27],0)
                end
            end
        end
        return v1,v2,v3,v4,v5,v10,v6,v7,v0,v8,v9
    end
end)

# block kernel 12
# arguments: #unvisited_stored#6417 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_use_dense#6414 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_use_dense#6414, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_be0f36c0a2914f4e9720ceee8ac6fbf4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v1,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 13
# arguments: #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#6414 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_use_dense#6414, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_21ba9febc8b240ca917f77b0ae9bc738(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #unvisited_use_dense#6414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, #unvisited_use_dense#6414, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6b8d5c884a444f03aacbc35b38c3458e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v12,v0,v7,v8,v9,v10,v11
    end
end)

# block kernel 15
# arguments: #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_nnz#6429 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6392_use_dense#6427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_to_sparse#6428 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_to_sparse#6428, ##frontier#6392_use_dense#6427, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_c84ef67590f54553a5b4bcd40b046e7c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),v2[v32,v30])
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
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.01 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 16
# arguments: ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6427 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6427, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_95bdbd2afca04d978392b68d2baf7e38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 17
# arguments: #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_c0d8d27ef27a4f8cb7fbd9a19bbaa31a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),v2[v29,v27]),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),v2[v29,v27])
                        end
                    end
                end
            end
        end
        return v3,v10,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 18
# arguments: ##frontier#6392_stored#6430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6427 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6427, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0fb6f4c43b9f460b8c575d83e3bde477(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,1)))
        return v2,v12,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 19
# arguments: #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6427 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6427, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_caf004598bf04e388bdb940edf507291(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 20
# arguments: ##frontier#6392_use_dense#6427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fa31e06fe7694e8e8d6c7d909cebba76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 21
# arguments: #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_nnz#6433 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6392_use_dense#6431 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_to_sparse#6432 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_to_sparse#6432, ##frontier#6392_use_dense#6431, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_ebdd440caf9e49c28b0bc2d7f2ff908a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),v2[Finch.follow(v32),v30])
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
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.01 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 22
# arguments: ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6431 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6431, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_95bdbd2afca04d978392b68d2baf7e38

# block kernel 23
# arguments: #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_594e3e5ef5a646bc8139d0f0e15df62e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),v2[Finch.follow(v29),v27]),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),v2[Finch.follow(v29),v27])
                        end
                    end
                end
            end
        end
        return v3,v10,v0,v4,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 24
# arguments: ##frontier#6392_stored#6434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6431 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6431, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_0fb6f4c43b9f460b8c575d83e3bde477

# block kernel 25
# arguments: #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6431 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6431, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_caf004598bf04e388bdb940edf507291

# block kernel 26
# arguments: ##frontier#6392_use_dense#6431 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_fa31e06fe7694e8e8d6c7d909cebba76

# block kernel 27
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_3d35846137aa4cca9f8c6aea1535aab5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= (v1[v29,v28] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v0,v2,v11
    end
end)

# block kernel 28
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz#6420 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#6418 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#6419 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_to_sparse#6419, #unvisited_use_dense#6418, G, frontier, level, level_idx, unvisited
# reuses kernel_a26c95f681f6403a91c23efd67ada68b

# block kernel 29
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#6418 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_use_dense#6418, G, frontier, level, level_idx, unvisited
# reuses kernel_ea39df0e059a4fd88630d3938a8d7448

# block kernel 30
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, G, frontier, level, level_idx, unvisited
# reuses kernel_2d17bac541d5407abbb088be13e75eea

# block kernel 31
# arguments: #unvisited_stored#6421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_use_dense#6418 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_use_dense#6418, G, frontier, level, level_idx, unvisited
# reuses kernel_be0f36c0a2914f4e9720ceee8ac6fbf4

# block kernel 32
# arguments: #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#6418 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_use_dense#6418, G, frontier, level, level_idx, unvisited
# reuses kernel_21ba9febc8b240ca917f77b0ae9bc738

# block kernel 33
# arguments: #unvisited_use_dense#6418 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, #unvisited_use_dense#6418, G, frontier, level, level_idx, unvisited
# reuses kernel_6b8d5c884a444f03aacbc35b38c3458e

# block kernel 34
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_nnz#6437 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6392_use_dense#6435 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_to_sparse#6436 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_to_sparse#6436, ##frontier#6392_use_dense#6435, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_0cbdbb1de2da4a1d8c965b50c2ff654b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),v2[v32,v30])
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
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.01 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 35
# arguments: ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6435 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6435, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_95bdbd2afca04d978392b68d2baf7e38

# block kernel 36
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_ff5d635f13624502bc356c3471378d22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),v2[v29,v27]),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),v2[v29,v27])
                        end
                    end
                end
            end
        end
        return v3,v10,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 37
# arguments: ##frontier#6392_stored#6438 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6435 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6435, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_0fb6f4c43b9f460b8c575d83e3bde477

# block kernel 38
# arguments: #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6435 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6435, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_caf004598bf04e388bdb940edf507291

# block kernel 39
# arguments: ##frontier#6392_use_dense#6435 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_fa31e06fe7694e8e8d6c7d909cebba76

# block kernel 40
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_nnz#6441 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6392_use_dense#6439 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_to_sparse#6440 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_to_sparse#6440, ##frontier#6392_use_dense#6439, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_ce9d5f08912f453ca85d0441e9c53748(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),v2[Finch.follow(v32),v30])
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
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.01 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 41
# arguments: ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6439 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6439, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_95bdbd2afca04d978392b68d2baf7e38

# block kernel 42
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_0e43911ff80642dab2ae3fa7e68f85d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),v2[Finch.follow(v29),v27]),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),v2[Finch.follow(v29),v27])
                        end
                    end
                end
            end
        end
        return v3,v10,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 43
# arguments: ##frontier#6392_stored#6442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6439, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_0fb6f4c43b9f460b8c575d83e3bde477

# block kernel 44
# arguments: #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_use_dense#6439 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_use_dense#6439, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_caf004598bf04e388bdb940edf507291

# block kernel 45
# arguments: ##frontier#6392_use_dense#6439 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_fa31e06fe7694e8e8d6c7d909cebba76

# block kernel 46
# arguments: ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#6408 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#6406 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#6407 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_to_sparse#6407, #frontier_use_dense#6406, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_00196a0a11c847f58560bcc30465eae7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.01 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v1,v2,v10,v13,v12,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 47
# arguments: ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6406 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_use_dense#6406, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_e2cd3aee660b43129753da6f8cf6acb3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 48
# arguments: ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_d403d8882c8d4654b030a4829a3bc070(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 49
# arguments: #frontier_stored#6409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_use_dense#6406, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f326a1f3833d475ca688f40abbe64b29(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,1)))
        return v2,v3,v4,v5,v12,v6,v7,v8,v1,v9,v10,v11
    end
end)

# block kernel 50
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6406 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_use_dense#6406, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_b2ed5cc2a80c43fd99d20978d63ee51d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v1,v2,v3,v11,v4,v5,v6,v7,v0,v8,v9,v10
    end
end)

# block kernel 51
# arguments: #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#6408 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#6406 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#6407 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_to_sparse#6407, #frontier_use_dense#6406, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_57629942d135475bbab1c5c1e39a78ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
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
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.01 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v1,v2,v0,v10,v13,v12,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 52
# arguments: #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6406 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_use_dense#6406, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_da4d024b44e140c9bf95bc09447374ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 53
# arguments: #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_373168fd070243169f106d514405f64a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 54
# arguments: #frontier_stored#6409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_use_dense#6406, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
# reuses kernel_f326a1f3833d475ca688f40abbe64b29

# block kernel 55
# arguments: #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_use_dense#6406 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_use_dense#6406, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_b6210c352fa3403cb9785d1bb1f3f5e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v1,v2,v0,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 56
# arguments: #frontier_use_dense#6406 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #frontier_use_dense#6406, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1a7a380fce3f4e3286e2b140e90a4ded(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v12,v0,v6,v7,v8,v9,v10,v1,v11
    end
end)

# block kernel 57
# arguments: #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_c53f6b08cb6c498cabe17a6fbe4a43d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                v12[] |= v0[v30,v29]
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v12,v11
    end
end)

# block kernel 58
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_alt#6423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6392 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6405 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_alt#6423, ##frontier#6392_in_dense#6426, #frontier#6392, #frontier_alt#6402, #frontier_in_dense#6405, #unvisited_alt#6410, #unvisited_in_dense#6413, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_0e11fe19d6924aa393c440412aef0ac3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                v12[] |= v0[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v12,v11
    end
end)

# block kernel 59
# arguments: #unvisited_in_dense#6413 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6392_in_dense#6426 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #unvisited_in_alt#6422 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6392_in_dense#6426, #unvisited_in_alt#6422, level
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b72323c69d5a4b4896e7650e4195a497(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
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
    local _init_arg_6395, _init_arg_6396, level, _init_arg_6397, _init_arg_6398, unvisited, frontier, level_idx, nonempty, _init_arg_6399, _init_arg_6400, _frontier_6392, _init_arg_6403, _init_arg_6404, _frontier_alt_6402, _frontier_in_dense_6405, _init_arg_6411, _init_arg_6412, _unvisited_alt_6410, _unvisited_in_dense_6413, _init_arg_6424, _init_arg_6425, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _unvisited_nnz_6416, _unvisited_use_dense_6414, _unvisited_to_sparse_6415, _unvisited_stored_6417, __frontier_6392_nnz_6429, __frontier_6392_use_dense_6427, __frontier_6392_to_sparse_6428, __frontier_6392_stored_6430, __frontier_6392_nnz_6433, __frontier_6392_use_dense_6431, __frontier_6392_to_sparse_6432, __frontier_6392_stored_6434, _unvisited_nnz_6420, _unvisited_use_dense_6418, _unvisited_to_sparse_6419, _unvisited_stored_6421, __frontier_6392_nnz_6437, __frontier_6392_use_dense_6435, __frontier_6392_to_sparse_6436, __frontier_6392_stored_6438, __frontier_6392_nnz_6441, __frontier_6392_use_dense_6439, __frontier_6392_to_sparse_6440, __frontier_6392_stored_6442, _frontier_nnz_6408, _frontier_use_dense_6406, _frontier_to_sparse_6407, _frontier_stored_6409, _unvisited_in_alt_6422
    glam_args = (G, S, )
    _init_arg_6395 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6396 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6395, _init_arg_6396, G, S, ) = kernel_0c817eaedc514a3db732d551421e3226(S, G, _init_arg_6395, _init_arg_6396)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_6395[]) * Int(_init_arg_6396[]))), Int(_init_arg_6396[])), Int(_init_arg_6395[])))
    _init_arg_6395 = glam_release!(_init_arg_6395, glam_args)
    _init_arg_6396 = glam_release!(_init_arg_6396, glam_args)
    _init_arg_6397 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6398 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6397, _init_arg_6398, G, S, level, ) = kernel_36843bad26144a0cad3a074f4b68c70d(S, G, level, _init_arg_6397, _init_arg_6398)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6397[]) * Int(_init_arg_6398[]))), Int(_init_arg_6398[])), Int(_init_arg_6397[])))
    _init_arg_6397 = glam_release!(_init_arg_6397, glam_args)
    _init_arg_6398 = glam_release!(_init_arg_6398, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_6399 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6400 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6399, _init_arg_6400, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_eeaad7a6624949668a9ca7e1172e8cb7(S, G, level, unvisited, frontier, level_idx, nonempty, _init_arg_6399, _init_arg_6400, finch_size(S, 0), finch_size(S, 1), finch_size(frontier, 0), finch_size(frontier, 1))
    _frontier_6392 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6399[]) * Int(_init_arg_6400[]))), Int(_init_arg_6400[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_6399[]) + 1)), zeros(Bool, Int(_init_arg_6399[]) * Int(_init_arg_6400[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_6399[])))
    _init_arg_6399 = glam_release!(_init_arg_6399, glam_args)
    _init_arg_6400 = glam_release!(_init_arg_6400, glam_args)
    _init_arg_6403 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6404 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_6392, _init_arg_6403, _init_arg_6404, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_114904b161504abb8303b66bc069d8d1(frontier, _frontier_6392, G, level, level_idx, nonempty, unvisited, _init_arg_6403, _init_arg_6404)
    _frontier_alt_6402 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6403[]) * Int(_init_arg_6404[]))), Int(_init_arg_6404[])), Int(_init_arg_6403[])))
    _init_arg_6403 = glam_release!(_init_arg_6403, glam_args)
    _init_arg_6404 = glam_release!(_init_arg_6404, glam_args)
    _frontier_in_dense_6405 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_6411 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6412 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _init_arg_6411, _init_arg_6412, G, frontier, level, level_idx, nonempty, ) = kernel_40d2632bf01f4d5d91e69a0200fc266d(unvisited, _frontier_6392, _frontier_alt_6402, G, frontier, level, level_idx, nonempty, _frontier_in_dense_6405, _init_arg_6411, _init_arg_6412)
    unvisited = glam_release!(unvisited, glam_args)
    _unvisited_alt_6410 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6411[]) * Int(_init_arg_6412[]))), Int(_init_arg_6412[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_6411[]) + 1)), zeros(Bool, Int(_init_arg_6411[]) * Int(_init_arg_6412[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_6411[])))
    _init_arg_6411 = glam_release!(_init_arg_6411, glam_args)
    _init_arg_6412 = glam_release!(_init_arg_6412, glam_args)
    _unvisited_in_dense_6413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_6424 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6425 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_6402, _frontier_in_dense_6405, _init_arg_6424, _init_arg_6425, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, nonempty, ) = kernel_3b6785006dae451fb977890652be1a54(_frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, G, frontier, level, level_idx, nonempty, _unvisited_in_dense_6413, _init_arg_6424, _init_arg_6425)
    _frontier_6392 = glam_release!(_frontier_6392, glam_args)
    __frontier_6392_alt_6423 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6424[]) * Int(_init_arg_6425[]))), Int(_init_arg_6425[])), Int(_init_arg_6424[])))
    _init_arg_6424 = glam_release!(_init_arg_6424, glam_args)
    _init_arg_6425 = glam_release!(_init_arg_6425, glam_args)
    __frontier_6392_in_dense_6426 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, nonempty, ) = kernel_c753426ce125401e80c289d6e130d5bb(__frontier_6392_alt_6423, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, nonempty, __frontier_6392_in_dense_6426)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
        _frontier_6392 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
        nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_ac98cb38bf694a45922456505f9b10dc(level, frontier, level_idx, G, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, unvisited, _frontier_6392, nonempty, finch_size(level, 0), finch_size(level, 1), finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1))
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_6405[]
                (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_af95f98747e14497b2c5e497ab8b83ca(level, _frontier_alt_6402, level_idx, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, unvisited, finch_size(_frontier_alt_6402, 0), finch_size(_frontier_alt_6402, 1))
                if _unvisited_in_dense_6413[]
                    _unvisited_in_dense_6413 = glam_release!(_unvisited_in_dense_6413, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
                    _unvisited_nnz_6416 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_6414 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_6415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_to_sparse_6415, _unvisited_use_dense_6414, G, frontier, level, level_idx, unvisited, ) = kernel_a26c95f681f6403a91c23efd67ada68b(level, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, G, frontier, level_idx, unvisited, _unvisited_nnz_6416, _unvisited_use_dense_6414, _unvisited_to_sparse_6415, finch_size(level, 0), finch_size(level, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
                    _unvisited_nnz_6416 = glam_release!(_unvisited_nnz_6416, glam_args)
                    if _unvisited_to_sparse_6415[]
                        _unvisited_to_sparse_6415 = glam_release!(_unvisited_to_sparse_6415, glam_args)
                        _unvisited_alt_6410 = glam_release!(_unvisited_alt_6410, glam_args)
                        _unvisited_alt_6410 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_use_dense_6414, G, frontier, level, level_idx, unvisited, ) = kernel_ea39df0e059a4fd88630d3938a8d7448(unvisited, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_use_dense_6414, G, frontier, level, level_idx, _unvisited_alt_6410, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_6415 = glam_release!(_unvisited_to_sparse_6415, glam_args)
                    end
                else
                    _unvisited_in_dense_6413 = glam_release!(_unvisited_in_dense_6413, glam_args)
                    _unvisited_alt_6410 = glam_release!(_unvisited_alt_6410, glam_args)
                    _unvisited_alt_6410 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, G, frontier, level, level_idx, unvisited, ) = kernel_2d17bac541d5407abbb088be13e75eea(level, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, G, frontier, level_idx, unvisited, _unvisited_alt_6410, finch_size(level, 0), finch_size(level, 1))
                    _unvisited_stored_6417 = glam_dimension_size(_unvisited_alt_6410, 1)
                    _unvisited_use_dense_6414 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_use_dense_6414, G, frontier, level, level_idx, unvisited, ) = kernel_be0f36c0a2914f4e9720ceee8ac6fbf4(_unvisited_stored_6417, _unvisited_alt_6410, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_6414)
                    _unvisited_stored_6417 = glam_release!(_unvisited_stored_6417, glam_args)
                    if _unvisited_use_dense_6414[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_unvisited_alt_6410, 0), finch_size(_unvisited_alt_6410, 1), ))
                        (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_use_dense_6414, G, frontier, level, level_idx, unvisited, ) = kernel_21ba9febc8b240ca917f77b0ae9bc738(_unvisited_alt_6410, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_use_dense_6414, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_6410, 0), finch_size(_unvisited_alt_6410, 1))
                    end
                end
                _unvisited_in_dense_6413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, _unvisited_use_dense_6414, G, frontier, level, level_idx, unvisited, ) = kernel_6b8d5c884a444f03aacbc35b38c3458e(_unvisited_use_dense_6414, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_6413)
                if _unvisited_use_dense_6414[]
                    _unvisited_use_dense_6414 = glam_release!(_unvisited_use_dense_6414, glam_args)
                    if __frontier_6392_in_dense_6426[]
                        __frontier_6392_in_dense_6426 = glam_release!(__frontier_6392_in_dense_6426, glam_args)
                        __frontier_6392_alt_6423 = glam_release!(__frontier_6392_alt_6423, glam_args)
                        __frontier_6392_alt_6423 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_6402, 0), finch_size(G, 1), ))
                        __frontier_6392_nnz_6429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6392_use_dense_6427 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6392_to_sparse_6428 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6392_alt_6423, __frontier_6392_to_sparse_6428, __frontier_6392_use_dense_6427, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_c84ef67590f54553a5b4bcd40b046e7c(_frontier_alt_6402, G, unvisited, _frontier_6392, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, frontier, level, level_idx, __frontier_6392_alt_6423, __frontier_6392_nnz_6429, __frontier_6392_use_dense_6427, __frontier_6392_to_sparse_6428, finch_size(_frontier_alt_6402, 0), finch_size(_frontier_alt_6402, 1), finch_size(G, 1), finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1))
                        __frontier_6392_nnz_6429 = glam_release!(__frontier_6392_nnz_6429, glam_args)
                        if __frontier_6392_to_sparse_6428[]
                            __frontier_6392_to_sparse_6428 = glam_release!(__frontier_6392_to_sparse_6428, glam_args)
                            _frontier_6392 = glam_release!(_frontier_6392, glam_args)
                            _frontier_6392 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1), ))
                            (__frontier_6392_alt_6423, __frontier_6392_use_dense_6427, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_95bdbd2afca04d978392b68d2baf7e38(__frontier_6392_alt_6423, __frontier_6392_use_dense_6427, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, _frontier_6392, finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1))
                        else
                            __frontier_6392_to_sparse_6428 = glam_release!(__frontier_6392_to_sparse_6428, glam_args)
                        end
                    else
                        __frontier_6392_in_dense_6426 = glam_release!(__frontier_6392_in_dense_6426, glam_args)
                        _frontier_6392 = glam_release!(_frontier_6392, glam_args)
                        _frontier_6392 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_6402, 0), finch_size(G, 1), ))
                        (__frontier_6392_alt_6423, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_c0d8d27ef27a4f8cb7fbd9a19bbaa31a(_frontier_alt_6402, G, unvisited, __frontier_6392_alt_6423, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, frontier, level, level_idx, _frontier_6392, finch_size(_frontier_alt_6402, 0), finch_size(_frontier_alt_6402, 1), finch_size(G, 1))
                        __frontier_6392_stored_6430 = glam_dimension_size(_frontier_6392, 1)
                        __frontier_6392_use_dense_6427 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6392_alt_6423, __frontier_6392_use_dense_6427, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_0fb6f4c43b9f460b8c575d83e3bde477(__frontier_6392_stored_6430, _frontier_6392, __frontier_6392_alt_6423, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_use_dense_6427)
                        __frontier_6392_stored_6430 = glam_release!(__frontier_6392_stored_6430, glam_args)
                        if __frontier_6392_use_dense_6427[]
                            __frontier_6392_alt_6423 = glam_release!(__frontier_6392_alt_6423, glam_args)
                            __frontier_6392_alt_6423 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1), ))
                            (__frontier_6392_alt_6423, __frontier_6392_use_dense_6427, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_caf004598bf04e388bdb940edf507291(_frontier_6392, __frontier_6392_use_dense_6427, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_alt_6423, finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1))
                        end
                    end
                    __frontier_6392_in_dense_6426 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_fa31e06fe7694e8e8d6c7d909cebba76(__frontier_6392_use_dense_6427, __frontier_6392_alt_6423, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_in_dense_6426)
                    __frontier_6392_use_dense_6427 = glam_release!(__frontier_6392_use_dense_6427, glam_args)
                else
                    _unvisited_use_dense_6414 = glam_release!(_unvisited_use_dense_6414, glam_args)
                    if __frontier_6392_in_dense_6426[]
                        __frontier_6392_in_dense_6426 = glam_release!(__frontier_6392_in_dense_6426, glam_args)
                        __frontier_6392_alt_6423 = glam_release!(__frontier_6392_alt_6423, glam_args)
                        __frontier_6392_alt_6423 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_6402, 0), finch_size(G, 1), ))
                        __frontier_6392_nnz_6433 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6392_use_dense_6431 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6392_to_sparse_6432 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6392_alt_6423, __frontier_6392_to_sparse_6432, __frontier_6392_use_dense_6431, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_ebdd440caf9e49c28b0bc2d7f2ff908a(_frontier_alt_6402, G, _unvisited_alt_6410, _frontier_6392, _frontier_in_dense_6405, _unvisited_in_dense_6413, frontier, level, level_idx, unvisited, __frontier_6392_alt_6423, __frontier_6392_nnz_6433, __frontier_6392_use_dense_6431, __frontier_6392_to_sparse_6432, finch_size(_frontier_alt_6402, 0), finch_size(_frontier_alt_6402, 1), finch_size(G, 1), finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1))
                        __frontier_6392_nnz_6433 = glam_release!(__frontier_6392_nnz_6433, glam_args)
                        if __frontier_6392_to_sparse_6432[]
                            __frontier_6392_to_sparse_6432 = glam_release!(__frontier_6392_to_sparse_6432, glam_args)
                            _frontier_6392 = glam_release!(_frontier_6392, glam_args)
                            _frontier_6392 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1), ))
                            (__frontier_6392_alt_6423, __frontier_6392_use_dense_6431, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_95bdbd2afca04d978392b68d2baf7e38(__frontier_6392_alt_6423, __frontier_6392_use_dense_6431, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, _frontier_6392, finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1))
                        else
                            __frontier_6392_to_sparse_6432 = glam_release!(__frontier_6392_to_sparse_6432, glam_args)
                        end
                    else
                        __frontier_6392_in_dense_6426 = glam_release!(__frontier_6392_in_dense_6426, glam_args)
                        _frontier_6392 = glam_release!(_frontier_6392, glam_args)
                        _frontier_6392 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_6402, 0), finch_size(G, 1), ))
                        (__frontier_6392_alt_6423, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_594e3e5ef5a646bc8139d0f0e15df62e(_frontier_alt_6402, G, _unvisited_alt_6410, __frontier_6392_alt_6423, _frontier_in_dense_6405, _unvisited_in_dense_6413, frontier, level, level_idx, unvisited, _frontier_6392, finch_size(_frontier_alt_6402, 0), finch_size(_frontier_alt_6402, 1), finch_size(G, 1))
                        __frontier_6392_stored_6434 = glam_dimension_size(_frontier_6392, 1)
                        __frontier_6392_use_dense_6431 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6392_alt_6423, __frontier_6392_use_dense_6431, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_0fb6f4c43b9f460b8c575d83e3bde477(__frontier_6392_stored_6434, _frontier_6392, __frontier_6392_alt_6423, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_use_dense_6431)
                        __frontier_6392_stored_6434 = glam_release!(__frontier_6392_stored_6434, glam_args)
                        if __frontier_6392_use_dense_6431[]
                            __frontier_6392_alt_6423 = glam_release!(__frontier_6392_alt_6423, glam_args)
                            __frontier_6392_alt_6423 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1), ))
                            (__frontier_6392_alt_6423, __frontier_6392_use_dense_6431, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_caf004598bf04e388bdb940edf507291(_frontier_6392, __frontier_6392_use_dense_6431, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_alt_6423, finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1))
                        end
                    end
                    __frontier_6392_in_dense_6426 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_fa31e06fe7694e8e8d6c7d909cebba76(__frontier_6392_use_dense_6431, __frontier_6392_alt_6423, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_in_dense_6426)
                    __frontier_6392_use_dense_6431 = glam_release!(__frontier_6392_use_dense_6431, glam_args)
                end
            else
                (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_3d35846137aa4cca9f8c6aea1535aab5(level, frontier, level_idx, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, unvisited, finch_size(frontier, 0), finch_size(frontier, 1))
                if _unvisited_in_dense_6413[]
                    _unvisited_in_dense_6413 = glam_release!(_unvisited_in_dense_6413, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
                    _unvisited_nnz_6420 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_6418 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_6419 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_to_sparse_6419, _unvisited_use_dense_6418, G, frontier, level, level_idx, unvisited, ) = kernel_a26c95f681f6403a91c23efd67ada68b(level, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, G, frontier, level_idx, unvisited, _unvisited_nnz_6420, _unvisited_use_dense_6418, _unvisited_to_sparse_6419, finch_size(level, 0), finch_size(level, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
                    _unvisited_nnz_6420 = glam_release!(_unvisited_nnz_6420, glam_args)
                    if _unvisited_to_sparse_6419[]
                        _unvisited_to_sparse_6419 = glam_release!(_unvisited_to_sparse_6419, glam_args)
                        _unvisited_alt_6410 = glam_release!(_unvisited_alt_6410, glam_args)
                        _unvisited_alt_6410 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_use_dense_6418, G, frontier, level, level_idx, unvisited, ) = kernel_ea39df0e059a4fd88630d3938a8d7448(unvisited, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_use_dense_6418, G, frontier, level, level_idx, _unvisited_alt_6410, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_6419 = glam_release!(_unvisited_to_sparse_6419, glam_args)
                    end
                else
                    _unvisited_in_dense_6413 = glam_release!(_unvisited_in_dense_6413, glam_args)
                    _unvisited_alt_6410 = glam_release!(_unvisited_alt_6410, glam_args)
                    _unvisited_alt_6410 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, G, frontier, level, level_idx, unvisited, ) = kernel_2d17bac541d5407abbb088be13e75eea(level, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, G, frontier, level_idx, unvisited, _unvisited_alt_6410, finch_size(level, 0), finch_size(level, 1))
                    _unvisited_stored_6421 = glam_dimension_size(_unvisited_alt_6410, 1)
                    _unvisited_use_dense_6418 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_use_dense_6418, G, frontier, level, level_idx, unvisited, ) = kernel_be0f36c0a2914f4e9720ceee8ac6fbf4(_unvisited_stored_6421, _unvisited_alt_6410, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_6418)
                    _unvisited_stored_6421 = glam_release!(_unvisited_stored_6421, glam_args)
                    if _unvisited_use_dense_6418[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_unvisited_alt_6410, 0), finch_size(_unvisited_alt_6410, 1), ))
                        (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_use_dense_6418, G, frontier, level, level_idx, unvisited, ) = kernel_21ba9febc8b240ca917f77b0ae9bc738(_unvisited_alt_6410, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_use_dense_6418, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_6410, 0), finch_size(_unvisited_alt_6410, 1))
                    end
                end
                _unvisited_in_dense_6413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, _unvisited_use_dense_6418, G, frontier, level, level_idx, unvisited, ) = kernel_6b8d5c884a444f03aacbc35b38c3458e(_unvisited_use_dense_6418, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_6413)
                if _unvisited_use_dense_6418[]
                    _unvisited_use_dense_6418 = glam_release!(_unvisited_use_dense_6418, glam_args)
                    if __frontier_6392_in_dense_6426[]
                        __frontier_6392_in_dense_6426 = glam_release!(__frontier_6392_in_dense_6426, glam_args)
                        __frontier_6392_alt_6423 = glam_release!(__frontier_6392_alt_6423, glam_args)
                        __frontier_6392_alt_6423 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                        __frontier_6392_nnz_6437 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6392_use_dense_6435 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6392_to_sparse_6436 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6392_alt_6423, __frontier_6392_to_sparse_6436, __frontier_6392_use_dense_6435, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_0cbdbb1de2da4a1d8c965b50c2ff654b(frontier, G, unvisited, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, level, level_idx, __frontier_6392_alt_6423, __frontier_6392_nnz_6437, __frontier_6392_use_dense_6435, __frontier_6392_to_sparse_6436, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1))
                        __frontier_6392_nnz_6437 = glam_release!(__frontier_6392_nnz_6437, glam_args)
                        if __frontier_6392_to_sparse_6436[]
                            __frontier_6392_to_sparse_6436 = glam_release!(__frontier_6392_to_sparse_6436, glam_args)
                            _frontier_6392 = glam_release!(_frontier_6392, glam_args)
                            _frontier_6392 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1), ))
                            (__frontier_6392_alt_6423, __frontier_6392_use_dense_6435, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_95bdbd2afca04d978392b68d2baf7e38(__frontier_6392_alt_6423, __frontier_6392_use_dense_6435, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, _frontier_6392, finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1))
                        else
                            __frontier_6392_to_sparse_6436 = glam_release!(__frontier_6392_to_sparse_6436, glam_args)
                        end
                    else
                        __frontier_6392_in_dense_6426 = glam_release!(__frontier_6392_in_dense_6426, glam_args)
                        _frontier_6392 = glam_release!(_frontier_6392, glam_args)
                        _frontier_6392 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__frontier_6392_alt_6423, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_ff5d635f13624502bc356c3471378d22(frontier, G, unvisited, __frontier_6392_alt_6423, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, level, level_idx, _frontier_6392, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_6392_stored_6438 = glam_dimension_size(_frontier_6392, 1)
                        __frontier_6392_use_dense_6435 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6392_alt_6423, __frontier_6392_use_dense_6435, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_0fb6f4c43b9f460b8c575d83e3bde477(__frontier_6392_stored_6438, _frontier_6392, __frontier_6392_alt_6423, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_use_dense_6435)
                        __frontier_6392_stored_6438 = glam_release!(__frontier_6392_stored_6438, glam_args)
                        if __frontier_6392_use_dense_6435[]
                            __frontier_6392_alt_6423 = glam_release!(__frontier_6392_alt_6423, glam_args)
                            __frontier_6392_alt_6423 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1), ))
                            (__frontier_6392_alt_6423, __frontier_6392_use_dense_6435, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_caf004598bf04e388bdb940edf507291(_frontier_6392, __frontier_6392_use_dense_6435, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_alt_6423, finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1))
                        end
                    end
                    __frontier_6392_in_dense_6426 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_fa31e06fe7694e8e8d6c7d909cebba76(__frontier_6392_use_dense_6435, __frontier_6392_alt_6423, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_in_dense_6426)
                    __frontier_6392_use_dense_6435 = glam_release!(__frontier_6392_use_dense_6435, glam_args)
                else
                    _unvisited_use_dense_6418 = glam_release!(_unvisited_use_dense_6418, glam_args)
                    if __frontier_6392_in_dense_6426[]
                        __frontier_6392_in_dense_6426 = glam_release!(__frontier_6392_in_dense_6426, glam_args)
                        __frontier_6392_alt_6423 = glam_release!(__frontier_6392_alt_6423, glam_args)
                        __frontier_6392_alt_6423 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                        __frontier_6392_nnz_6441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6392_use_dense_6439 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6392_to_sparse_6440 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6392_alt_6423, __frontier_6392_to_sparse_6440, __frontier_6392_use_dense_6439, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_ce9d5f08912f453ca85d0441e9c53748(frontier, G, _unvisited_alt_6410, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_in_dense_6413, level, level_idx, unvisited, __frontier_6392_alt_6423, __frontier_6392_nnz_6441, __frontier_6392_use_dense_6439, __frontier_6392_to_sparse_6440, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1))
                        __frontier_6392_nnz_6441 = glam_release!(__frontier_6392_nnz_6441, glam_args)
                        if __frontier_6392_to_sparse_6440[]
                            __frontier_6392_to_sparse_6440 = glam_release!(__frontier_6392_to_sparse_6440, glam_args)
                            _frontier_6392 = glam_release!(_frontier_6392, glam_args)
                            _frontier_6392 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1), ))
                            (__frontier_6392_alt_6423, __frontier_6392_use_dense_6439, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_95bdbd2afca04d978392b68d2baf7e38(__frontier_6392_alt_6423, __frontier_6392_use_dense_6439, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, _frontier_6392, finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1))
                        else
                            __frontier_6392_to_sparse_6440 = glam_release!(__frontier_6392_to_sparse_6440, glam_args)
                        end
                    else
                        __frontier_6392_in_dense_6426 = glam_release!(__frontier_6392_in_dense_6426, glam_args)
                        _frontier_6392 = glam_release!(_frontier_6392, glam_args)
                        _frontier_6392 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__frontier_6392_alt_6423, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_0e43911ff80642dab2ae3fa7e68f85d3(frontier, G, _unvisited_alt_6410, __frontier_6392_alt_6423, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_in_dense_6413, level, level_idx, unvisited, _frontier_6392, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_6392_stored_6442 = glam_dimension_size(_frontier_6392, 1)
                        __frontier_6392_use_dense_6439 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6392_alt_6423, __frontier_6392_use_dense_6439, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_0fb6f4c43b9f460b8c575d83e3bde477(__frontier_6392_stored_6442, _frontier_6392, __frontier_6392_alt_6423, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_use_dense_6439)
                        __frontier_6392_stored_6442 = glam_release!(__frontier_6392_stored_6442, glam_args)
                        if __frontier_6392_use_dense_6439[]
                            __frontier_6392_alt_6423 = glam_release!(__frontier_6392_alt_6423, glam_args)
                            __frontier_6392_alt_6423 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1), ))
                            (__frontier_6392_alt_6423, __frontier_6392_use_dense_6439, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_caf004598bf04e388bdb940edf507291(_frontier_6392, __frontier_6392_use_dense_6439, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_alt_6423, finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1))
                        end
                    end
                    __frontier_6392_in_dense_6426 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_fa31e06fe7694e8e8d6c7d909cebba76(__frontier_6392_use_dense_6439, __frontier_6392_alt_6423, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, __frontier_6392_in_dense_6426)
                    __frontier_6392_use_dense_6439 = glam_release!(__frontier_6392_use_dense_6439, glam_args)
                end
            end
            if __frontier_6392_in_dense_6426[]
                if _frontier_in_dense_6405[]
                    _frontier_in_dense_6405 = glam_release!(_frontier_in_dense_6405, glam_args)
                    _frontier_alt_6402 = glam_release!(_frontier_alt_6402, glam_args)
                    _frontier_alt_6402 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1), ))
                    _frontier_nnz_6408 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_6406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_6407 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_to_sparse_6407, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_00196a0a11c847f58560bcc30465eae7(__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, _frontier_alt_6402, _frontier_nnz_6408, _frontier_use_dense_6406, _frontier_to_sparse_6407, finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1))
                    _frontier_nnz_6408 = glam_release!(_frontier_nnz_6408, glam_args)
                    if _frontier_to_sparse_6407[]
                        _frontier_to_sparse_6407 = glam_release!(_frontier_to_sparse_6407, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1), ))
                        (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_e2cd3aee660b43129753da6f8cf6acb3(__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, level, level_idx, unvisited, frontier, finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1))
                    else
                        _frontier_to_sparse_6407 = glam_release!(_frontier_to_sparse_6407, glam_args)
                    end
                else
                    _frontier_in_dense_6405 = glam_release!(_frontier_in_dense_6405, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1), ))
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_d403d8882c8d4654b030a4829a3bc070(__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _unvisited_alt_6410, _unvisited_in_dense_6413, G, level, level_idx, unvisited, frontier, finch_size(__frontier_6392_alt_6423, 0), finch_size(__frontier_6392_alt_6423, 1))
                    _frontier_stored_6409 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_6406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_f326a1f3833d475ca688f40abbe64b29(_frontier_stored_6409, frontier, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _unvisited_alt_6410, _unvisited_in_dense_6413, G, level, level_idx, unvisited, _frontier_use_dense_6406)
                    _frontier_stored_6409 = glam_release!(_frontier_stored_6409, glam_args)
                    if _frontier_use_dense_6406[]
                        _frontier_alt_6402 = glam_release!(_frontier_alt_6402, glam_args)
                        _frontier_alt_6402 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(frontier, 1), ))
                        (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_b2ed5cc2a80c43fd99d20978d63ee51d(frontier, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, level, level_idx, unvisited, _frontier_alt_6402, finch_size(frontier, 0), finch_size(frontier, 1))
                    end
                end
            else
                if _frontier_in_dense_6405[]
                    _frontier_in_dense_6405 = glam_release!(_frontier_in_dense_6405, glam_args)
                    _frontier_alt_6402 = glam_release!(_frontier_alt_6402, glam_args)
                    _frontier_alt_6402 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1), ))
                    _frontier_nnz_6408 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_6406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_6407 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_to_sparse_6407, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_57629942d135475bbab1c5c1e39a78ea(_frontier_6392, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, _frontier_alt_6402, _frontier_nnz_6408, _frontier_use_dense_6406, _frontier_to_sparse_6407, finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1), finch_size(_frontier_alt_6402, 0), finch_size(_frontier_alt_6402, 1))
                    _frontier_nnz_6408 = glam_release!(_frontier_nnz_6408, glam_args)
                    if _frontier_to_sparse_6407[]
                        _frontier_to_sparse_6407 = glam_release!(_frontier_to_sparse_6407, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_6402, 0), finch_size(_frontier_alt_6402, 1), ))
                        (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_da4d024b44e140c9bf95bc09447374ca(_frontier_alt_6402, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_6402, 0), finch_size(_frontier_alt_6402, 1))
                    else
                        _frontier_to_sparse_6407 = glam_release!(_frontier_to_sparse_6407, glam_args)
                    end
                else
                    _frontier_in_dense_6405 = glam_release!(_frontier_in_dense_6405, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1), ))
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_373168fd070243169f106d514405f64a(_frontier_6392, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_alt_6402, _unvisited_alt_6410, _unvisited_in_dense_6413, G, level, level_idx, unvisited, frontier, finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1))
                    _frontier_stored_6409 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_6406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_f326a1f3833d475ca688f40abbe64b29(_frontier_stored_6409, frontier, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _unvisited_alt_6410, _unvisited_in_dense_6413, G, level, level_idx, unvisited, _frontier_use_dense_6406)
                    _frontier_stored_6409 = glam_release!(_frontier_stored_6409, glam_args)
                    if _frontier_use_dense_6406[]
                        _frontier_alt_6402 = glam_release!(_frontier_alt_6402, glam_args)
                        _frontier_alt_6402 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1), ))
                        (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_b6210c352fa3403cb9785d1bb1f3f5e9(_frontier_6392, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, _frontier_alt_6402, finch_size(_frontier_6392, 0), finch_size(_frontier_6392, 1))
                    end
                end
            end
            _frontier_in_dense_6405 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _frontier_use_dense_6406, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, ) = kernel_1a7a380fce3f4e3286e2b140e90a4ded(_frontier_use_dense_6406, level_idx, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, unvisited, _frontier_in_dense_6405)
            if _frontier_use_dense_6406[]
                _frontier_use_dense_6406 = glam_release!(_frontier_use_dense_6406, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_c53f6b08cb6c498cabe17a6fbe4a43d6(_frontier_alt_6402, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, unvisited, nonempty, finch_size(_frontier_alt_6402, 0), finch_size(_frontier_alt_6402, 1))
            else
                _frontier_use_dense_6406 = glam_release!(_frontier_use_dense_6406, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_0e11fe19d6924aa393c440412aef0ac3(frontier, __frontier_6392_alt_6423, __frontier_6392_in_dense_6426, _frontier_6392, _frontier_alt_6402, _frontier_in_dense_6405, _unvisited_alt_6410, _unvisited_in_dense_6413, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_6392_alt_6423 = glam_release!(__frontier_6392_alt_6423, glam_args)
    _frontier_6392 = glam_release!(_frontier_6392, glam_args)
    _frontier_alt_6402 = glam_release!(_frontier_alt_6402, glam_args)
    _unvisited_alt_6410 = glam_release!(_unvisited_alt_6410, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_6405[]
        _frontier_in_dense_6405 = glam_release!(_frontier_in_dense_6405, glam_args)
    else
        _frontier_in_dense_6405 = glam_release!(_frontier_in_dense_6405, glam_args)
    end
    _unvisited_in_alt_6422 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_6392_in_dense_6426, _unvisited_in_alt_6422, level, ) = kernel_b72323c69d5a4b4896e7650e4195a497(_unvisited_in_dense_6413, __frontier_6392_in_dense_6426, level, _unvisited_in_alt_6422)
    _unvisited_in_dense_6413 = glam_release!(_unvisited_in_dense_6413, glam_args)
    if _unvisited_in_alt_6422[]
        _unvisited_in_alt_6422 = glam_release!(_unvisited_in_alt_6422, glam_args)
    else
        _unvisited_in_alt_6422 = glam_release!(_unvisited_in_alt_6422, glam_args)
    end
    if __frontier_6392_in_dense_6426[]
        __frontier_6392_in_dense_6426 = glam_release!(__frontier_6392_in_dense_6426, glam_args)
    else
        __frontier_6392_in_dense_6426 = glam_release!(__frontier_6392_in_dense_6426, glam_args)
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
