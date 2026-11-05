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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#4817 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4818 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#4817, #init_arg#4818, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_2b0abc73a0e14ca6a7818a925503d743(v0,v1,v2,v3)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#4819 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4820 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#4819, #init_arg#4820, G, S, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_403f3c6d83e547328b6ead0c0b0abb3a(v0,v1,v2,v3,v4)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v1,0)
        return v3,v4,v1,v0,v2
    end
end)

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#4825 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4826 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#4825, #init_arg#4826, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_84ee493d17174cdca8e43e9539568f6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v17,v18)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#4833 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4834 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#4824, #frontier_in_dense#4827, #init_arg#4833, #init_arg#4834, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_6c959fe0c97142138acc77dc7580212f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= false
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v7,v8,v9,v2,v3,v4,v5,v6
    end
end)

# block kernel 4
# arguments: #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6e22a83ceaaf45829c9caa84e8abbbcb(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v8,v3,v4,v5,v6,v7
    end
end)

# block kernel 5
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
        v16 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_01b68467fbbb4d9ab43ff80ae53f3fc2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v23,v24)
        for v25 = 1:v13
            for v26 = 1:v14
                v0[v26,v25] |= (v1[v26,v25] * v2[])
            end
        end
        v8 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                v8[v28,v27] <<Finch.initwrite(false)>>= isequal(v0[v28,v27],0)
            end
        end
        v9 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                if !isequal(v1[v30,v29],false)
                    for v31 = 1:v16
                        if !isequal(Finch.and(Finch.and(v1[v30,v29],v3[v31,v30]),v8[v31,v29]),false)
                            v9[v31,v29] |= Finch.and(Finch.and(v1[v30,v29],v3[v31,v30]),v8[v31,v29])
                        end
                    end
                end
            end
        end
        v2[] += 1
        v10 .= false
        for v32 = 1:v23
            for v33 = 1:v24
                v10[] |= v9[v33,v32]
            end
        end
        return v4,v5,v6,v7,v3,v9,v0,v2,v10,v8
    end
end)

# block kernel 6
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_staged#5039 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#4845, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_804aab41c1aa44cfbd2bed932c455dac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v26,v27)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],false)
                    v11[v28,v29] <<Finch.initwrite(false)>>= v0[v29,v28]
                end
            end
        end
        v10 .= false
        for v30 = 1:v26
            for v31 = 1:v27
                if !isequal(v11[v31,v30],false)
                    v10[v31,v30] <<Finch.initwrite(false)>>= v11[v31,v30]
                end
            end
        end
        return v10,v1,v2,v3,v4,v0,v5,v6,v7,v8,v9
    end
end)

# block kernel 7
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_8171c06f327d49b3b2fdd9432de8ecf1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v17,v18)
        for v29 = 1:v17
            for v30 = 1:v18
                v0[v30,v29] |= (v1[v30,v29] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v0,v2,v14
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz#4838 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#4836 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#4837 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_to_sparse#4837, #unvisited_use_dense#4836, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_10e515e5522746769c9dfff5c40c9c4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v29,v30)
        v13 .= false
        for v31 = 1:v17
            for v32 = 1:v18
                v13[v32,v31] <<Finch.initwrite(false)>>= isequal(v0[v32,v31],0)
            end
        end
        v14 .= 0
        for v33 = 1:v29
            for v34 = 1:v30
                v14[] += !isequal(v13[v34,v33],false)
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > (0.01 * (finch_size(v13,0) * finch_size(v13,1))))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v15,v10,v11,v0,v12,v13
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#4836 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_use_dense#4836, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_319e0adb0b4f444096f4dfe5c80b9509(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v29 = 1:v15
            for v30 = 1:v16
                if !isequal(v0[v30,v29],false)
                    v14[v30,v29] <<Finch.initwrite(false)>>= v0[v30,v29]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v14,v9,v10,v11,v12,v13,v0
    end
end)

# block kernel 10
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_487bd0c1451f4bafa21c667f0f397728(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(isequal(v0[v29,v28],0),false)
                    v13[v29,v28] <<Finch.initwrite(false)>>= isequal(v0[v29,v28],0)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v13,v9,v10,v0,v11,v12
    end
end)

# block kernel 11
# arguments: #unvisited_stored#4839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_use_dense#4836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_use_dense#4836, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e15752c293ea461e9c5e77fdc2a59deb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v15,v10,v11,v12,v13,v14
    end
end)

# block kernel 12
# arguments: #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#4836 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_use_dense#4836, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_af7a536b91d24be09ef1c502f824eb76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v29 = 1:v15
            for v30 = 1:v16
                v14[v30,v29] <<Finch.initwrite(false)>>= v0[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 13
# arguments: #unvisited_use_dense#4836 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, #unvisited_use_dense#4836, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6df8aa16c3cd474896c65ea316858587(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v15,v0,v10,v11,v12,v13,v14
    end
end)

# block kernel 14
# arguments: #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#4848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#4849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#4850 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #push_pull_condition#4850, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4f006575785b43898546c521df457954(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(finch_size(v0,1),v3[]),1))
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v4,0)),1)) * max(min(v5[],finch_size(v1,1)),1))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v3,v6,v7,v8,v2,v5,v0,v9,v17,v10,v11,v4,v12,v13,v14,v1
    end
end)

# block kernel 15
# arguments: #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#5506 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier#4814, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_99c684ca458c48bbba34dc8d168b4a2d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        for v33 = 1:v17
            for v34 = 1:v19
                if !isequal(v2[v34,v33],false)
                    v16 .= false
                    for v35 = 1:v18
                        v16[] |= Finch.and(Finch.and(v0[v35,v33],v1[v35,v34]),v2[v34,v33])
                    end
                    if !isequal(v16[],false)
                        v15[v34,v33] |= v16[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v15,v0,v8,v9,v10,v11,v12,v13,v14,v2
    end
end)

# block kernel 16
# arguments: #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier#4814, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_ddd752951b75497b8e9278e83bec3dc4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                if !isequal(v0[v33,v32],false)
                    for v34 = 1:v19
                        if !isequal(Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),v2[v34,v32]),false)
                            v15[v34,v32] |= Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),v2[v34,v32])
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v15,v0,v9,v10,v11,v1,v12,v13,v14,v2
    end
end)

# block kernel 17
# arguments: #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#4832_stored#4852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#4855 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#4856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#4857 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #push_pull_condition#4857, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2f32fa246dcf4233a9c3ed25b73a33c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)) * max(min(finch_size(v0,1),v4[]),1))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v5,0)),1)) * max(min(v6[],v3[]),1))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v7,v4,v8,v9,v2,v6,v0,v10,v18,v1,v11,v5,v12,v13,v14,v15
    end
end)

# block kernel 18
# arguments: #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#5663 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier#4814, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_90e2585ce7664c799411c1d0cf21ba3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        for v33 = 1:v17
            for v34 = 1:v19
                if !isequal(v2[v34,v33],false)
                    v16 .= false
                    for v35 = 1:v18
                        v16[] |= Finch.and(Finch.and(v0[v35,v33],v1[v35,v34]),v2[v34,v33])
                    end
                    if !isequal(v16[],false)
                        v15[v34,v33] |= v16[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v15,v0,v8,v2,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 19
# arguments: #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier#4814, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_f1ee36bc8784465b957fafa758a5b60f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                if !isequal(v0[v33,v32],false)
                    for v34 = 1:v19
                        if !isequal(Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),v2[Finch.follow(v34),v32]),false)
                            v15[v34,v32] |= Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),v2[Finch.follow(v34),v32])
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v15,v0,v9,v2,v10,v1,v11,v12,v13,v14
    end
end)

# block kernel 20
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_729d50cf6337482fb385210e2e22b30a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v17,v18)
        for v29 = 1:v17
            for v30 = 1:v18
                v0[v30,v29] |= (v1[v30,v29] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v0,v2,v14
    end
end)

# block kernel 21
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz#4842 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#4840 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#4841 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_to_sparse#4841, #unvisited_use_dense#4840, G, frontier, level, level_idx, unvisited
# reuses kernel_10e515e5522746769c9dfff5c40c9c4d

# block kernel 22
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#4840 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_use_dense#4840, G, frontier, level, level_idx, unvisited
# reuses kernel_319e0adb0b4f444096f4dfe5c80b9509

# block kernel 23
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, G, frontier, level, level_idx, unvisited
# reuses kernel_487bd0c1451f4bafa21c667f0f397728

# block kernel 24
# arguments: #unvisited_stored#4843 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_use_dense#4840 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_use_dense#4840, G, frontier, level, level_idx, unvisited
# reuses kernel_e15752c293ea461e9c5e77fdc2a59deb

# block kernel 25
# arguments: #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#4840 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_use_dense#4840, G, frontier, level, level_idx, unvisited
# reuses kernel_af7a536b91d24be09ef1c502f824eb76

# block kernel 26
# arguments: #unvisited_use_dense#4840 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, #unvisited_use_dense#4840, G, frontier, level, level_idx, unvisited
# reuses kernel_6df8aa16c3cd474896c65ea316858587

# block kernel 27
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#4859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#4862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#4863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#4864 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #push_pull_condition#4864, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0ded91f8f9fa45e5a1d657c070c985a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(v3[],v4[]),1))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v3[],finch_size(v5,0)),1)) * max(min(v6[],finch_size(v1,1)),1))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v7,v8,v4,v9,v2,v6,v10,v11,v18,v12,v13,v5,v0,v14,v15,v1
    end
end)

# block kernel 28
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#6100 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier#4814, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_773a56a4aa60471cb1257e8b7d7eabaf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        for v33 = 1:v17
            for v34 = 1:v19
                if !isequal(v2[v34,v33],false)
                    v16 .= false
                    for v35 = 1:v18
                        v16[] |= Finch.and(Finch.and(v0[Finch.follow(v35),v33],v1[v35,v34]),v2[v34,v33])
                    end
                    if !isequal(v16[],false)
                        v15[v34,v33] |= v16[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v15,v8,v9,v10,v11,v12,v0,v13,v14,v2
    end
end)

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier#4814, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_759a9cf74a374d12b6ac009286d95969(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                if !isequal(v0[v33,v32],false)
                    for v34 = 1:v19
                        if !isequal(Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),v2[v34,v32]),false)
                            v15[v34,v32] |= Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),v2[v34,v32])
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v1,v0,v13,v14,v2
    end
end)

# block kernel 30
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#4832_stored#4866 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#4867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#4870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#4871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#4872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #push_pull_condition#4872, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e2559131937b4f62b468d56e64d0ea7d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)) * max(min(v4[],v5[]),1))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v4[],finch_size(v6,0)),1)) * max(min(v7[],v3[]),1))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v8,v9,v10,v5,v2,v7,v11,v12,v19,v1,v13,v6,v0,v14,v15,v16
    end
end)

# block kernel 31
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#6259 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier#4814, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_ccd44fc6cab040e79da295bbca07fedc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        for v33 = 1:v17
            for v34 = 1:v19
                if !isequal(v2[v34,v33],false)
                    v16 .= false
                    for v35 = 1:v18
                        v16[] |= Finch.and(Finch.and(v0[Finch.follow(v35),v33],v1[v35,v34]),v2[v34,v33])
                    end
                    if !isequal(v16[],false)
                        v15[v34,v33] |= v16[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v15,v8,v9,v2,v10,v11,v0,v12,v13,v14
    end
end)

# block kernel 32
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier#4814, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_94544b69150d49f3951dd38bd76f662b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                if !isequal(v0[v33,v32],false)
                    for v34 = 1:v19
                        if !isequal(Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),v2[Finch.follow(v34),v32]),false)
                            v15[v34,v32] |= Finch.and(Finch.and(v0[v33,v32],v1[v34,v33]),v2[Finch.follow(v34),v32])
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v15,v9,v10,v2,v11,v1,v0,v12,v13,v14
    end
end)

# block kernel 33
# arguments: #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#4830 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#4828 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#4829 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_to_sparse#4829, #frontier_use_dense#4828, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v32 = 1
        v33 = 1
    Finch.@finch_kernel function kernel_04ac443af4de4fc284630ff45a583cf5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v32,v33)
        v14 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                v14[v35,v34] <<Finch.initwrite(false)>>= v0[v35,v34]
            end
        end
        v15 .= 0
        for v36 = 1:v32
            for v37 = 1:v33
                v15[] += !isequal(v14[v37,v36],false)
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > (0.01 * (finch_size(v14,0) * finch_size(v14,1))))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v1,v2,v3,v4,v5,v6,v14,v17,v16,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 34
# arguments: #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#4828 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_use_dense#4828, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_2fa59853f25945dd83cc893cf816cd47(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v29 = 1:v15
            for v30 = 1:v16
                if !isequal(v0[v30,v29],false)
                    v14[v30,v29] <<Finch.initwrite(false)>>= v0[v30,v29]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

# block kernel 35
# arguments: #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier#4814, #frontier_alt#4824, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_4374b3535bbe40f886c6bd19e4f3ccab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v31 = 1:v15
            for v32 = 1:v16
                if !isequal(v0[v32,v31],false)
                    v14[v32,v31] <<Finch.initwrite(false)>>= v0[v32,v31]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

# block kernel 36
# arguments: #frontier_stored#4831 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#4828 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier#4814, #frontier_alt#4824, #frontier_use_dense#4828, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9a8f09f239b14df49c26e1cf6e569a92(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v1,v13,v14,v15
    end
end)

# block kernel 37
# arguments: #frontier#4814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#4828 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_use_dense#4828, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_f10ef9947a4040848ca94a2c4dac58b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                v15[v33,v32] <<Finch.initwrite(false)>>= v0[v33,v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 38
# arguments: #frontier_use_dense#4828 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #frontier_use_dense#4828, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1665053d34db4174b875213120ce373c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v15,v0,v9,v10,v11,v12,v13,v1,v14
    end
end)

# block kernel 39
# arguments: #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_3a2e2205a7dd4dbe9562afe740684f64(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v30 = 1:v16
            for v31 = 1:v17
                v15[] |= v0[v31,v30]
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v15,v14
    end
end)

# block kernel 40
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#4845_stored#4846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4851_stored#4853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4858_stored#4860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#4865_stored#4868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#4845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#4847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#4824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#4827 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#4832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#4845_stored#4846, ##G_T#4851_stored#4853, ##G_T#4858_stored#4860, ##G_T#4865_stored#4868, #G_T#4845, #G_stored#4847, #frontier_alt#4824, #frontier_in_dense#4827, #unvisited_alt#4832, #unvisited_in_dense#4835, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_d8f8c973047f4ba29f56a64754bc1bba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v30 = 1:v16
            for v31 = 1:v17
                v15[] |= v0[v31,v30]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v15,v14
    end
end)

# block kernel 41
# arguments: #unvisited_in_dense#4835 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #unvisited_in_alt#4844 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #unvisited_in_alt#4844, level
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_977cf46e597f438a8f3f80253e7a488e(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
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
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))

function multi_source_bfs(G, S)
    local _init_arg_4817, _init_arg_4818, level, _init_arg_4819, _init_arg_4820, unvisited, frontier, level_idx, nonempty, _init_arg_4825, _init_arg_4826, _frontier_alt_4824, _frontier_in_dense_4827, _init_arg_4833, _init_arg_4834, _unvisited_alt_4832, _unvisited_in_dense_4835, _frontier_4814, __G_T_4845_found_4873, _G_T_4845, __G_T_4845_staged_5039, _G_stored_4847, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _unvisited_nnz_4838, _unvisited_use_dense_4836, _unvisited_to_sparse_4837, _unvisited_stored_4839, _push_pull_cost_4848, _push_pull_cost_4849, _push_pull_condition_4850, _short_circuit_5506, __unvisited_alt_4832_stored_4852, _push_pull_cost_4855, _push_pull_cost_4856, _push_pull_condition_4857, _short_circuit_5663, _unvisited_nnz_4842, _unvisited_use_dense_4840, _unvisited_to_sparse_4841, _unvisited_stored_4843, _frontier_stored_4859, _push_pull_cost_4862, _push_pull_cost_4863, _push_pull_condition_4864, _short_circuit_6100, __unvisited_alt_4832_stored_4866, _frontier_stored_4867, _push_pull_cost_4870, _push_pull_cost_4871, _push_pull_condition_4872, _short_circuit_6259, _frontier_nnz_4830, _frontier_use_dense_4828, _frontier_to_sparse_4829, _frontier_stored_4831, _unvisited_in_alt_4844
    glam_args = (G, S, )
    _init_arg_4817 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_4818 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4817, _init_arg_4818, G, S, ) = kernel_2b0abc73a0e14ca6a7818a925503d743(S, G, _init_arg_4817, _init_arg_4818)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_4817[]) * Int(_init_arg_4818[]))), Int(_init_arg_4818[])), Int(_init_arg_4817[])))
    _init_arg_4817 = glam_release!(_init_arg_4817, glam_args)
    _init_arg_4818 = glam_release!(_init_arg_4818, glam_args)
    _init_arg_4819 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_4820 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4819, _init_arg_4820, G, S, level, ) = kernel_403f3c6d83e547328b6ead0c0b0abb3a(S, G, level, _init_arg_4819, _init_arg_4820)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_4819[]) * Int(_init_arg_4820[]))), Int(_init_arg_4820[])), Int(_init_arg_4819[])))
    _init_arg_4819 = glam_release!(_init_arg_4819, glam_args)
    _init_arg_4820 = glam_release!(_init_arg_4820, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_4825 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_4826 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4825, _init_arg_4826, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_84ee493d17174cdca8e43e9539568f6c(S, G, level, unvisited, frontier, level_idx, nonempty, _init_arg_4825, _init_arg_4826, finch_size(S, 0), finch_size(S, 1), finch_size(frontier, 0), finch_size(frontier, 1))
    _frontier_alt_4824 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_4825[]) * Int(_init_arg_4826[]))), Int(_init_arg_4826[])), Int(_init_arg_4825[])))
    _init_arg_4825 = glam_release!(_init_arg_4825, glam_args)
    _init_arg_4826 = glam_release!(_init_arg_4826, glam_args)
    _frontier_in_dense_4827 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_4833 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_4834 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_4824, _frontier_in_dense_4827, _init_arg_4833, _init_arg_4834, G, frontier, level, level_idx, nonempty, ) = kernel_6c959fe0c97142138acc77dc7580212f(unvisited, _frontier_alt_4824, G, frontier, level, level_idx, nonempty, _frontier_in_dense_4827, _init_arg_4833, _init_arg_4834)
    unvisited = glam_release!(unvisited, glam_args)
    _unvisited_alt_4832 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_4833[]) * Int(_init_arg_4834[]))), Int(_init_arg_4834[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_4833[]) + 1)), zeros(Bool, Int(_init_arg_4833[]) * Int(_init_arg_4834[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_4833[])))
    _init_arg_4833 = glam_release!(_init_arg_4833, glam_args)
    _init_arg_4834 = glam_release!(_init_arg_4834, glam_args)
    _unvisited_in_dense_4835 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, nonempty, ) = kernel_6e22a83ceaaf45829c9caa84e8abbbcb(_frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, G, frontier, level, level_idx, nonempty, _unvisited_in_dense_4835)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
        _frontier_4814 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
        nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(frontier, glam_args)
        (_frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_01b68467fbbb4d9ab43ff80ae53f3fc2(level, frontier, level_idx, G, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, unvisited, _frontier_4814, nonempty, finch_size(level, 0), finch_size(level, 1), finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(_frontier_4814, 0), finch_size(_frontier_4814, 1))
        __G_T_4845_found_4873 = glam_has_transpose(G, (1, 0,))
        if __G_T_4845_found_4873[]
            __G_T_4845_found_4873 = glam_release!(__G_T_4845_found_4873, glam_args)
            _G_T_4845 = glam_transpose(G, (1, 0,))
        else
            __G_T_4845_found_4873 = glam_release!(__G_T_4845_found_4873, glam_args)
            _G_T_4845 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), finch_size(G, 0), ))
            __G_T_4845_staged_5039 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), finch_size(G, 0), ))
            (_G_T_4845, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_804aab41c1aa44cfbd2bed932c455dac(G, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, frontier, level, level_idx, nonempty, unvisited, _G_T_4845, __G_T_4845_staged_5039, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_4845_staged_5039, 0), finch_size(__G_T_4845_staged_5039, 1))
            __G_T_4845_staged_5039 = glam_release!(__G_T_4845_staged_5039, glam_args)
        end
        _G_stored_4847 = glam_dimension_size(G, 1)
        __G_T_4845_stored_4846 = glam_dimension_size(_G_T_4845, 1)
        __G_T_4851_stored_4853 = glam_dimension_size(_G_T_4845, 1)
        __G_T_4858_stored_4860 = glam_dimension_size(_G_T_4845, 1)
        __G_T_4865_stored_4868 = glam_dimension_size(_G_T_4845, 1)
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_4827[]
                (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_8171c06f327d49b3b2fdd9432de8ecf1(level, _frontier_alt_4824, level_idx, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, unvisited, finch_size(_frontier_alt_4824, 0), finch_size(_frontier_alt_4824, 1))
                if _unvisited_in_dense_4835[]
                    _unvisited_in_dense_4835 = glam_release!(_unvisited_in_dense_4835, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
                    _unvisited_nnz_4838 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_4836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_4837 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_to_sparse_4837, _unvisited_use_dense_4836, G, frontier, level, level_idx, unvisited, ) = kernel_10e515e5522746769c9dfff5c40c9c4d(level, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, G, frontier, level_idx, unvisited, _unvisited_nnz_4838, _unvisited_use_dense_4836, _unvisited_to_sparse_4837, finch_size(level, 0), finch_size(level, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
                    _unvisited_nnz_4838 = glam_release!(_unvisited_nnz_4838, glam_args)
                    if _unvisited_to_sparse_4837[]
                        _unvisited_to_sparse_4837 = glam_release!(_unvisited_to_sparse_4837, glam_args)
                        _unvisited_alt_4832 = glam_release!(_unvisited_alt_4832, glam_args)
                        _unvisited_alt_4832 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_use_dense_4836, G, frontier, level, level_idx, unvisited, ) = kernel_319e0adb0b4f444096f4dfe5c80b9509(unvisited, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_use_dense_4836, G, frontier, level, level_idx, _unvisited_alt_4832, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_4837 = glam_release!(_unvisited_to_sparse_4837, glam_args)
                    end
                else
                    _unvisited_in_dense_4835 = glam_release!(_unvisited_in_dense_4835, glam_args)
                    _unvisited_alt_4832 = glam_release!(_unvisited_alt_4832, glam_args)
                    _unvisited_alt_4832 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, G, frontier, level, level_idx, unvisited, ) = kernel_487bd0c1451f4bafa21c667f0f397728(level, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, G, frontier, level_idx, unvisited, _unvisited_alt_4832, finch_size(level, 0), finch_size(level, 1))
                    _unvisited_stored_4839 = glam_dimension_size(_unvisited_alt_4832, 1)
                    _unvisited_use_dense_4836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_use_dense_4836, G, frontier, level, level_idx, unvisited, ) = kernel_e15752c293ea461e9c5e77fdc2a59deb(_unvisited_stored_4839, _unvisited_alt_4832, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_4836)
                    _unvisited_stored_4839 = glam_release!(_unvisited_stored_4839, glam_args)
                    if _unvisited_use_dense_4836[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_unvisited_alt_4832, 0), finch_size(_unvisited_alt_4832, 1), ))
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_use_dense_4836, G, frontier, level, level_idx, unvisited, ) = kernel_af7a536b91d24be09ef1c502f824eb76(_unvisited_alt_4832, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_use_dense_4836, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_4832, 0), finch_size(_unvisited_alt_4832, 1))
                    end
                end
                _unvisited_in_dense_4835 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, _unvisited_use_dense_4836, G, frontier, level, level_idx, unvisited, ) = kernel_6df8aa16c3cd474896c65ea316858587(_unvisited_use_dense_4836, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_4835)
                if _unvisited_use_dense_4836[]
                    _unvisited_use_dense_4836 = glam_release!(_unvisited_use_dense_4836, glam_args)
                    _push_pull_cost_4848 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_cost_4849 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_condition_4850 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _push_pull_condition_4850, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_4f006575785b43898546c521df457954(_frontier_alt_4824, unvisited, _G_T_4845, __G_T_4845_stored_4846, G, _G_stored_4847, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, frontier, level, level_idx, _push_pull_cost_4848, _push_pull_cost_4849, _push_pull_condition_4850)
                    _push_pull_cost_4848 = glam_release!(_push_pull_cost_4848, glam_args)
                    _push_pull_cost_4849 = glam_release!(_push_pull_cost_4849, glam_args)
                    if _push_pull_condition_4850[]
                        _push_pull_condition_4850 = glam_release!(_push_pull_condition_4850, glam_args)
                        _frontier_4814 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_4824, 0), finch_size(_G_T_4845, 0), ))
                        _short_circuit_5506 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_4814, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_99c684ca458c48bbba34dc8d168b4a2d(_frontier_alt_4824, _G_T_4845, unvisited, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_stored_4847, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, _frontier_4814, _short_circuit_5506, finch_size(_frontier_alt_4824, 0), finch_size(_frontier_alt_4824, 1), finch_size(_G_T_4845, 0))
                        _short_circuit_5506 = glam_release!(_short_circuit_5506, glam_args)
                    else
                        _push_pull_condition_4850 = glam_release!(_push_pull_condition_4850, glam_args)
                        _frontier_4814 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_4824, 0), finch_size(G, 1), ))
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_4814, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_ddd752951b75497b8e9278e83bec3dc4(_frontier_alt_4824, G, unvisited, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, frontier, level, level_idx, _frontier_4814, finch_size(_frontier_alt_4824, 0), finch_size(_frontier_alt_4824, 1), finch_size(G, 1))
                    end
                else
                    _unvisited_use_dense_4836 = glam_release!(_unvisited_use_dense_4836, glam_args)
                    __unvisited_alt_4832_stored_4852 = glam_dimension_size(_unvisited_alt_4832, 1)
                    _push_pull_cost_4855 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_cost_4856 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_condition_4857 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _push_pull_condition_4857, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_2f32fa246dcf4233a9c3ed25b73a33c2(_frontier_alt_4824, _unvisited_alt_4832, _G_T_4845, __unvisited_alt_4832_stored_4852, __G_T_4851_stored_4853, G, _G_stored_4847, __G_T_4845_stored_4846, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _frontier_in_dense_4827, _unvisited_in_dense_4835, frontier, level, level_idx, unvisited, _push_pull_cost_4855, _push_pull_cost_4856, _push_pull_condition_4857)
                    __unvisited_alt_4832_stored_4852 = glam_release!(__unvisited_alt_4832_stored_4852, glam_args)
                    _push_pull_cost_4855 = glam_release!(_push_pull_cost_4855, glam_args)
                    _push_pull_cost_4856 = glam_release!(_push_pull_cost_4856, glam_args)
                    if _push_pull_condition_4857[]
                        _push_pull_condition_4857 = glam_release!(_push_pull_condition_4857, glam_args)
                        _frontier_4814 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_4824, 0), finch_size(_G_T_4845, 0), ))
                        _short_circuit_5663 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_4814, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_90e2585ce7664c799411c1d0cf21ba3b(_frontier_alt_4824, _G_T_4845, _unvisited_alt_4832, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_stored_4847, _frontier_in_dense_4827, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, _frontier_4814, _short_circuit_5663, finch_size(_frontier_alt_4824, 0), finch_size(_frontier_alt_4824, 1), finch_size(_G_T_4845, 0))
                        _short_circuit_5663 = glam_release!(_short_circuit_5663, glam_args)
                    else
                        _push_pull_condition_4857 = glam_release!(_push_pull_condition_4857, glam_args)
                        _frontier_4814 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_4824, 0), finch_size(G, 1), ))
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_4814, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_f1ee36bc8784465b957fafa758a5b60f(_frontier_alt_4824, G, _unvisited_alt_4832, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_in_dense_4827, _unvisited_in_dense_4835, frontier, level, level_idx, unvisited, _frontier_4814, finch_size(_frontier_alt_4824, 0), finch_size(_frontier_alt_4824, 1), finch_size(G, 1))
                    end
                end
            else
                (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_729d50cf6337482fb385210e2e22b30a(level, frontier, level_idx, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, unvisited, finch_size(frontier, 0), finch_size(frontier, 1))
                if _unvisited_in_dense_4835[]
                    _unvisited_in_dense_4835 = glam_release!(_unvisited_in_dense_4835, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
                    _unvisited_nnz_4842 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_4840 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_4841 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_to_sparse_4841, _unvisited_use_dense_4840, G, frontier, level, level_idx, unvisited, ) = kernel_10e515e5522746769c9dfff5c40c9c4d(level, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, G, frontier, level_idx, unvisited, _unvisited_nnz_4842, _unvisited_use_dense_4840, _unvisited_to_sparse_4841, finch_size(level, 0), finch_size(level, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
                    _unvisited_nnz_4842 = glam_release!(_unvisited_nnz_4842, glam_args)
                    if _unvisited_to_sparse_4841[]
                        _unvisited_to_sparse_4841 = glam_release!(_unvisited_to_sparse_4841, glam_args)
                        _unvisited_alt_4832 = glam_release!(_unvisited_alt_4832, glam_args)
                        _unvisited_alt_4832 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_use_dense_4840, G, frontier, level, level_idx, unvisited, ) = kernel_319e0adb0b4f444096f4dfe5c80b9509(unvisited, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_use_dense_4840, G, frontier, level, level_idx, _unvisited_alt_4832, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_4841 = glam_release!(_unvisited_to_sparse_4841, glam_args)
                    end
                else
                    _unvisited_in_dense_4835 = glam_release!(_unvisited_in_dense_4835, glam_args)
                    _unvisited_alt_4832 = glam_release!(_unvisited_alt_4832, glam_args)
                    _unvisited_alt_4832 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, G, frontier, level, level_idx, unvisited, ) = kernel_487bd0c1451f4bafa21c667f0f397728(level, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, G, frontier, level_idx, unvisited, _unvisited_alt_4832, finch_size(level, 0), finch_size(level, 1))
                    _unvisited_stored_4843 = glam_dimension_size(_unvisited_alt_4832, 1)
                    _unvisited_use_dense_4840 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_use_dense_4840, G, frontier, level, level_idx, unvisited, ) = kernel_e15752c293ea461e9c5e77fdc2a59deb(_unvisited_stored_4843, _unvisited_alt_4832, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_4840)
                    _unvisited_stored_4843 = glam_release!(_unvisited_stored_4843, glam_args)
                    if _unvisited_use_dense_4840[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_unvisited_alt_4832, 0), finch_size(_unvisited_alt_4832, 1), ))
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_use_dense_4840, G, frontier, level, level_idx, unvisited, ) = kernel_af7a536b91d24be09ef1c502f824eb76(_unvisited_alt_4832, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_use_dense_4840, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_4832, 0), finch_size(_unvisited_alt_4832, 1))
                    end
                end
                _unvisited_in_dense_4835 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, _unvisited_use_dense_4840, G, frontier, level, level_idx, unvisited, ) = kernel_6df8aa16c3cd474896c65ea316858587(_unvisited_use_dense_4840, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_4835)
                if _unvisited_use_dense_4840[]
                    _unvisited_use_dense_4840 = glam_release!(_unvisited_use_dense_4840, glam_args)
                    _frontier_stored_4859 = glam_dimension_size(frontier, 1)
                    _push_pull_cost_4862 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_cost_4863 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_condition_4864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _push_pull_condition_4864, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_0ded91f8f9fa45e5a1d657c070c985a4(frontier, unvisited, _G_T_4845, _frontier_stored_4859, __G_T_4858_stored_4860, G, _G_stored_4847, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4865_stored_4868, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, level, level_idx, _push_pull_cost_4862, _push_pull_cost_4863, _push_pull_condition_4864)
                    _frontier_stored_4859 = glam_release!(_frontier_stored_4859, glam_args)
                    _push_pull_cost_4862 = glam_release!(_push_pull_cost_4862, glam_args)
                    _push_pull_cost_4863 = glam_release!(_push_pull_cost_4863, glam_args)
                    if _push_pull_condition_4864[]
                        _push_pull_condition_4864 = glam_release!(_push_pull_condition_4864, glam_args)
                        _frontier_4814 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_4845, 0), ))
                        _short_circuit_6100 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_4814, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_773a56a4aa60471cb1257e8b7d7eabaf(frontier, _G_T_4845, unvisited, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, level, level_idx, _frontier_4814, _short_circuit_6100, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_4845, 0))
                        _short_circuit_6100 = glam_release!(_short_circuit_6100, glam_args)
                    else
                        _push_pull_condition_4864 = glam_release!(_push_pull_condition_4864, glam_args)
                        _frontier_4814 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_4814, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_759a9cf74a374d12b6ac009286d95969(frontier, G, unvisited, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, level, level_idx, _frontier_4814, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                else
                    _unvisited_use_dense_4840 = glam_release!(_unvisited_use_dense_4840, glam_args)
                    __unvisited_alt_4832_stored_4866 = glam_dimension_size(_unvisited_alt_4832, 1)
                    _frontier_stored_4867 = glam_dimension_size(frontier, 1)
                    _push_pull_cost_4870 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_cost_4871 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_condition_4872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _push_pull_condition_4872, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_e2559131937b4f62b468d56e64d0ea7d(frontier, _unvisited_alt_4832, _G_T_4845, __unvisited_alt_4832_stored_4866, _frontier_stored_4867, __G_T_4865_stored_4868, G, _G_stored_4847, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_in_dense_4835, level, level_idx, unvisited, _push_pull_cost_4870, _push_pull_cost_4871, _push_pull_condition_4872)
                    __unvisited_alt_4832_stored_4866 = glam_release!(__unvisited_alt_4832_stored_4866, glam_args)
                    _frontier_stored_4867 = glam_release!(_frontier_stored_4867, glam_args)
                    _push_pull_cost_4870 = glam_release!(_push_pull_cost_4870, glam_args)
                    _push_pull_cost_4871 = glam_release!(_push_pull_cost_4871, glam_args)
                    if _push_pull_condition_4872[]
                        _push_pull_condition_4872 = glam_release!(_push_pull_condition_4872, glam_args)
                        _frontier_4814 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_4845, 0), ))
                        _short_circuit_6259 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_4814, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_ccd44fc6cab040e79da295bbca07fedc(frontier, _G_T_4845, _unvisited_alt_4832, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_in_dense_4835, G, level, level_idx, unvisited, _frontier_4814, _short_circuit_6259, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_4845, 0))
                        _short_circuit_6259 = glam_release!(_short_circuit_6259, glam_args)
                    else
                        _push_pull_condition_4872 = glam_release!(_push_pull_condition_4872, glam_args)
                        _frontier_4814 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_4814, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_94544b69150d49f3951dd38bd76f662b(frontier, G, _unvisited_alt_4832, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_in_dense_4835, level, level_idx, unvisited, _frontier_4814, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                end
            end
            if _frontier_in_dense_4827[]
                _frontier_in_dense_4827 = glam_release!(_frontier_in_dense_4827, glam_args)
                _frontier_alt_4824 = glam_release!(_frontier_alt_4824, glam_args)
                _frontier_alt_4824 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_4814, 0), finch_size(_frontier_4814, 1), ))
                _frontier_nnz_4830 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _frontier_use_dense_4828 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_4829 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_to_sparse_4829, _frontier_use_dense_4828, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_04ac443af4de4fc284630ff45a583cf5(_frontier_4814, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, _frontier_alt_4824, _frontier_nnz_4830, _frontier_use_dense_4828, _frontier_to_sparse_4829, finch_size(_frontier_4814, 0), finch_size(_frontier_4814, 1), finch_size(_frontier_alt_4824, 0), finch_size(_frontier_alt_4824, 1))
                _frontier_4814 = glam_release!(_frontier_4814, glam_args)
                _frontier_nnz_4830 = glam_release!(_frontier_nnz_4830, glam_args)
                if _frontier_to_sparse_4829[]
                    _frontier_to_sparse_4829 = glam_release!(_frontier_to_sparse_4829, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_4824, 0), finch_size(_frontier_alt_4824, 1), ))
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_use_dense_4828, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_2fa59853f25945dd83cc893cf816cd47(_frontier_alt_4824, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_use_dense_4828, _unvisited_alt_4832, _unvisited_in_dense_4835, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_4824, 0), finch_size(_frontier_alt_4824, 1))
                else
                    _frontier_to_sparse_4829 = glam_release!(_frontier_to_sparse_4829, glam_args)
                end
            else
                _frontier_in_dense_4827 = glam_release!(_frontier_in_dense_4827, glam_args)
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_4814, 0), finch_size(_frontier_4814, 1), ))
                (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_4814, _frontier_alt_4824, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_4374b3535bbe40f886c6bd19e4f3ccab(_frontier_4814, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _unvisited_alt_4832, _unvisited_in_dense_4835, G, level, level_idx, unvisited, frontier, finch_size(_frontier_4814, 0), finch_size(_frontier_4814, 1))
                _frontier_stored_4831 = glam_dimension_size(frontier, 1)
                _frontier_use_dense_4828 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_4814, _frontier_alt_4824, _frontier_use_dense_4828, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_9a8f09f239b14df49c26e1cf6e569a92(_frontier_stored_4831, frontier, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_4814, _frontier_alt_4824, _unvisited_alt_4832, _unvisited_in_dense_4835, G, level, level_idx, unvisited, _frontier_use_dense_4828)
                _frontier_stored_4831 = glam_release!(_frontier_stored_4831, glam_args)
                if _frontier_use_dense_4828[]
                    _frontier_alt_4824 = glam_release!(_frontier_alt_4824, glam_args)
                    _frontier_alt_4824 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_4814, 0), finch_size(_frontier_4814, 1), ))
                    (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_use_dense_4828, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_f10ef9947a4040848ca94a2c4dac58b3(_frontier_4814, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_use_dense_4828, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, _frontier_alt_4824, finch_size(_frontier_4814, 0), finch_size(_frontier_4814, 1))
                    _frontier_4814 = glam_release!(_frontier_4814, glam_args)
                else
                    _frontier_4814 = glam_release!(_frontier_4814, glam_args)
                end
            end
            _frontier_in_dense_4827 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _frontier_use_dense_4828, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, ) = kernel_1665053d34db4174b875213120ce373c(_frontier_use_dense_4828, level_idx, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, unvisited, _frontier_in_dense_4827)
            if _frontier_use_dense_4828[]
                _frontier_use_dense_4828 = glam_release!(_frontier_use_dense_4828, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_3a2e2205a7dd4dbe9562afe740684f64(_frontier_alt_4824, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, unvisited, nonempty, finch_size(_frontier_alt_4824, 0), finch_size(_frontier_alt_4824, 1))
            else
                _frontier_use_dense_4828 = glam_release!(_frontier_use_dense_4828, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_d8f8c973047f4ba29f56a64754bc1bba(frontier, __G_T_4845_stored_4846, __G_T_4851_stored_4853, __G_T_4858_stored_4860, __G_T_4865_stored_4868, _G_T_4845, _G_stored_4847, _frontier_alt_4824, _frontier_in_dense_4827, _unvisited_alt_4832, _unvisited_in_dense_4835, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    _frontier_alt_4824 = glam_release!(_frontier_alt_4824, glam_args)
    _unvisited_alt_4832 = glam_release!(_unvisited_alt_4832, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_4827[]
        _frontier_in_dense_4827 = glam_release!(_frontier_in_dense_4827, glam_args)
    else
        _frontier_in_dense_4827 = glam_release!(_frontier_in_dense_4827, glam_args)
    end
    _unvisited_in_alt_4844 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_unvisited_in_alt_4844, level, ) = kernel_977cf46e597f438a8f3f80253e7a488e(_unvisited_in_dense_4835, level, _unvisited_in_alt_4844)
    _unvisited_in_dense_4835 = glam_release!(_unvisited_in_dense_4835, glam_args)
    if _unvisited_in_alt_4844[]
        _unvisited_in_alt_4844 = glam_release!(_unvisited_in_alt_4844, glam_args)
    else
        _unvisited_in_alt_4844 = glam_release!(_unvisited_in_alt_4844, glam_args)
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
