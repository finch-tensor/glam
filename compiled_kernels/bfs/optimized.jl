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
    Finch.@finch_kernel function kernel_e9bd2231d6974d80b40a8d64df11c6d1(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_e1f5f7e0ab5a46319429f544202d4ac3(v0,v1,v2,v3)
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
    Finch.@finch_kernel function kernel_088cdc9a53a44603819aff82065d8c46(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v0,v1,v2
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_5248dbbeebb54b05a4fe087c68555fd1(v0,v1,v2,v3,v4,v5)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 1
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v5,v1,v0,v2,v4,v3
    end
end)

# block kernel 4
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#13 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#5, #frontier_in_dense#7, #init_arg#13, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_ebce7ac8a3964fa882f30a5bd1ae2aad(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= false
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v6,v7,v2,v3,v4,v5
    end
end)

# block kernel 5
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#60 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#5, #frontier_in_dense#7, #init_arg#60, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_8022b68b18e8495a998cbea8e8700b16(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v8,v3,v7,v4,v5,v0,v6
    end
end)

# block kernel 6
# arguments: #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#58 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#58, #frontier_alt#5, #frontier_in_dense#7, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_15bce03ea714447ab330e7ca9c963c30(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= true
        return v8,v0,v1,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 7
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#5, #frontier_in_dense#7, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_134b219cf1124a289af60ca652fa5d43(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v18 = 1:v11
            v0[v18] |= (v1[v18] * v2[])
        end
        v8 .= false
        for v19 = 1:v10
            v8[v19] <<Finch.initwrite(false)>>= isequal(v0[v19],0)
        end
        v9 .= false
        for v20 = 1:v11
            if !isequal(v1[v20],false)
                for v21 = 1:v13
                    if !isequal(Finch.and(Finch.and(v1[v20],v3[v21,v20]),v8[v21]),false)
                        v9[v21] |= Finch.and(Finch.and(v1[v20],v3[v21,v20]),v8[v21])
                    end
                end
            end
        end
        v2[] += 1
        return v4,v5,v6,v7,v3,v9,v0,v2,v8
    end
end)

# block kernel 8
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #init_arg#53 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#54 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#5, #frontier_in_dense#7, #init_arg#53, #init_arg#54, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_14bd83ddaac244c6bc2b6d523c706ba0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v9,v10,v3,v4,v0,v5,v6,v7,v8
    end
end)

# block kernel 9
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#24_staged#240 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#24, #frontier_alt#5, #frontier_in_dense#7, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_eca5214e1e1a4f588c28fc2c619f3249(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v20,v21)
        v10 .= false
        for v22 = 1:v11
            for v23 = 1:v12
                if !isequal(v0[v23,v22],false)
                    v10[v22,v23] <<Finch.initwrite(false)>>= v0[v23,v22]
                end
            end
        end
        v9 .= false
        for v24 = 1:v20
            for v25 = 1:v21
                if !isequal(v10[v25,v24],false)
                    v9[v25,v24] <<Finch.initwrite(false)>>= v10[v25,v24]
                end
            end
        end
        return v9,v1,v2,v3,v4,v0,v5,v6,v7,v8
    end
end)

# block kernel 10
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #init_arg#57 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #init_arg#57, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_254fb8a41d304e2a9502f2f78c49efd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v0,v13,v14
    end
end)

# block kernel 11
# arguments: ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #changed#55 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #changed#55, #frontier_alt#5, #frontier_in_dense#7, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_212d64001cf244b4a0de9a46cfc71d39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v15,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 12
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_ff9f5b6e9c594ce2a20fe37c54bf8357(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= 0
        for v26 = 1:v16
            v15[v26] <<Finch.initwrite(0)>>= v0[v26]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v0,v13,v14
    end
end)

# block kernel 13
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = 1
    Finch.@finch_kernel function kernel_81987d23507f461caed6f71ce1b603de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        for v26 = 1:v17
            v0[v26] |= (v1[v26] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v14,v0,v2,v15
    end
end)

# block kernel 14
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_to_sparse#16, #unvisited_use_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_692fabc4c56c4347a32110146c110314(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v27)
        v14 .= false
        for v28 = 1:v18
            v14[v28] <<Finch.initwrite(false)>>= isequal(v0[v28],0)
        end
        v15 .= 0
        for v29 = 1:v27
            v15[] += !isequal(v14[v29],false)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > (0.01 * finch_size(v14,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v17,v16,v11,v12,v0,v13,v14
    end
end)

# block kernel 15
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_use_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_use_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_bbc762b329c44ceba196e7a97635b5b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v26 = 1:v16
            if !isequal(v0[v26],false)
                v15[v26] <<Finch.initwrite(false)>>= v0[v26]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v15,v10,v11,v12,v13,v14,v0
    end
end)

# block kernel 16
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_f7e1e05cc1734f7b914217bcd24b561d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v25 = 1:v15
            if !isequal(isequal(v0[v25],0),false)
                v14[v25] <<Finch.initwrite(false)>>= isequal(v0[v25],0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v14,v10,v11,v0,v12,v13
    end
end)

# block kernel 17
# arguments: #unvisited_stored#18 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_use_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0e7ec353cb72444cabea35948d0a9119(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v16,v11,v12,v13,v14,v15
    end
end)

# block kernel 18
# arguments: #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_use_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_use_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_07ca26a23c8745b2aa01872548097d58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v26 = 1:v16
            v15[v26] <<Finch.initwrite(false)>>= v0[v26]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 19
# arguments: #unvisited_use_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, #unvisited_use_dense#15, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_be5007dd5d1749b6a9302779b93985f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v16,v0,v11,v12,v13,v14,v15
    end
end)

# block kernel 20
# arguments: #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #push_pull_condition#29, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4dd3d3f7bf3145aab1af3a9d36b9f102(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v3,v6,v7,v8,v0,v5,v2,v9,v10,v18,v11,v12,v4,v13,v14,v15,v1
    end
end)

# block kernel 21
# arguments: #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#800 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier#0, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{false, Bool}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_fd79a9140e5a494aa23dc7791651caa1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= false
        for v29 = 1:v19
            if !isequal(v2[v29],false)
                v17 .= false
                for v30 = 1:v18
                    v17[] |= Finch.and(Finch.and(v0[v30],v1[v30,v29]),v2[v29])
                end
                if !isequal(v17[],false)
                    v16[v29] |= v17[]
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v16,v0,v8,v9,v10,v11,v12,v13,v14,v15,v2
    end
end)

# block kernel 22
# arguments: #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier#0, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_8414c784087941e99ff5d00444a4c77a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v16 .= false
        for v28 = 1:v17
            if !isequal(v0[v28],false)
                for v29 = 1:v19
                    if !isequal(Finch.and(Finch.and(v0[v28],v1[v29,v28]),v2[v29]),false)
                        v16[v29] |= Finch.and(Finch.and(v0[v28],v1[v29,v28]),v2[v29])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v16,v0,v9,v10,v11,v12,v1,v13,v14,v15,v2
    end
end)

# block kernel 23
# arguments: #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#12_stored#31 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#34 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#35 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#36 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #push_pull_condition#36, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_79b10d3ef66340a5909b11be7991f584(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v6,v3,v7,v8,v0,v5,v2,v9,v10,v19,v11,v12,v4,v13,v14,v15,v16
    end
end)

# block kernel 24
# arguments: #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#947 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier#0, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{false, Bool}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_39c230a06af945cabc4388f204de4482(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= false
        for v29 = 1:v19
            if !isequal(v2[v29],false)
                v17 .= false
                for v30 = 1:v18
                    v17[] |= Finch.and(Finch.and(v0[v30],v1[v30,v29]),v2[v29])
                end
                if !isequal(v17[],false)
                    v16[v29] |= v17[]
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v16,v0,v8,v9,v2,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 25
# arguments: #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier#0, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_fa7e59f4fb6c40fe90d1360c468c4c80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v16 .= false
        for v28 = 1:v17
            if !isequal(v0[v28],false)
                for v29 = 1:v19
                    if !isequal(Finch.and(Finch.and(v0[v28],v1[v29,v28]),v2[Finch.follow(v29)]),false)
                        v16[v29] |= Finch.and(Finch.and(v0[v28],v1[v29,v28]),v2[Finch.follow(v29)])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v16,v0,v9,v10,v2,v11,v1,v12,v13,v14,v15
    end
end)

# block kernel 26
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = 1
    Finch.@finch_kernel function kernel_3696a90d992d4b20a7bceb13f6e67c63(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        for v26 = 1:v17
            v0[v26] |= (v1[v26] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v2,v15
    end
end)

# block kernel 27
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz#21 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#20 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_to_sparse#20, #unvisited_use_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_692fabc4c56c4347a32110146c110314

# block kernel 28
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_use_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_use_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_bbc762b329c44ceba196e7a97635b5b2

# block kernel 29
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, G, frontier, level, level_idx, unvisited
# reuses kernel_f7e1e05cc1734f7b914217bcd24b561d

# block kernel 30
# arguments: #unvisited_stored#22 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_use_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_0e7ec353cb72444cabea35948d0a9119

# block kernel 31
# arguments: #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_use_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_use_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_07ca26a23c8745b2aa01872548097d58

# block kernel 32
# arguments: #unvisited_use_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, #unvisited_use_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_be5007dd5d1749b6a9302779b93985f8

# block kernel 33
# arguments: #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#38 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#41 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#42 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#43 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #push_pull_condition#43, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5a5822d411c64dae98ffbfaa0d19d023(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v6,v7,v3,v8,v0,v5,v9,v10,v11,v19,v12,v13,v4,v14,v15,v16,v1
    end
end)

# block kernel 34
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#1357 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier#0, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{false, Bool}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_752fb0a464a648f39165d18416ecb1b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= false
        for v29 = 1:v19
            if !isequal(v2[v29],false)
                v17 .= false
                for v30 = 1:v18
                    v17[] |= Finch.and(Finch.and(v0[Finch.follow(v30)],v1[v30,v29]),v2[v29])
                end
                if !isequal(v17[],false)
                    v16[v29] |= v17[]
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v16,v8,v9,v10,v11,v12,v13,v0,v14,v15,v2
    end
end)

# block kernel 35
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier#0, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_a8b0df20ab864fc49ad6bf5eeff69891(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v16 .= false
        for v28 = 1:v17
            if !isequal(v0[v28],false)
                for v29 = 1:v19
                    if !isequal(Finch.and(Finch.and(v0[v28],v1[v29,v28]),v2[v29]),false)
                        v16[v29] |= Finch.and(Finch.and(v0[v28],v1[v29,v28]),v2[v29])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v1,v0,v14,v15,v2
    end
end)

# block kernel 36
# arguments: #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#12_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#46 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#49 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#50 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#51 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #push_pull_condition#51, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_42b6b98fd3404514a6af532ec367cc19(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v7,v8,v3,v0,v5,v9,v10,v11,v20,v12,v13,v4,v14,v15,v16,v17
    end
end)

# block kernel 37
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#1506 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier#0, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{false, Bool}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_e3011852a9834bad9920f51ad632cfe9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= false
        for v29 = 1:v19
            if !isequal(v2[v29],false)
                v17 .= false
                for v30 = 1:v18
                    v17[] |= Finch.and(Finch.and(v0[Finch.follow(v30)],v1[v30,v29]),v2[v29])
                end
                if !isequal(v17[],false)
                    v16[v29] |= v17[]
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v16,v8,v9,v10,v2,v11,v12,v0,v13,v14,v15
    end
end)

# block kernel 38
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier#0, #frontier_alt#5, #frontier_in_dense#7, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_fa2c0253aba64f67a8e36616a69f4e4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v16 .= false
        for v28 = 1:v17
            if !isequal(v0[v28],false)
                for v29 = 1:v19
                    if !isequal(Finch.and(Finch.and(v0[v28],v1[v29,v28]),v2[Finch.follow(v29)]),false)
                        v16[v29] |= Finch.and(Finch.and(v0[v28],v1[v29,v28]),v2[Finch.follow(v29)])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v2,v12,v1,v0,v13,v14,v15
    end
end)

# block kernel 39
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#10 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#9 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_to_sparse#9, #frontier_use_dense#8, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_5dd3262d8396461591fd481afd18f7d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v29)
        v15 .= false
        for v30 = 1:v19
            v15[v30] <<Finch.initwrite(false)>>= v0[v30]
        end
        v16 .= 0
        for v31 = 1:v29
            v16[] += !isequal(v15[v31],false)
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.01 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v1,v2,v3,v4,v5,v6,v15,v18,v17,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 40
# arguments: #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_use_dense#8, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_04989e787e85450d8b19e9ea012a1be0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v26 = 1:v16
            if !isequal(v0[v26],false)
                v15[v26] <<Finch.initwrite(false)>>= v0[v26]
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v15,v12,v13,v14
    end
end)

# block kernel 41
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier#0, #frontier_alt#5, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_a6482d38767248b197381859288b2812(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v27 = 1:v16
            if !isequal(v0[v27],false)
                v15[v27] <<Finch.initwrite(false)>>= v0[v27]
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v15,v12,v13,v14
    end
end)

# block kernel 42
# arguments: #frontier_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier#0, #frontier_alt#5, #frontier_use_dense#8, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6ecd0f1caf1d40e38a223c8abb533bc2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v17,v10,v11,v12,v13,v1,v14,v15,v16
    end
end)

# block kernel 43
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #frontier_alt#5, #frontier_use_dense#8, #level_prev#56, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = 1
    Finch.@finch_kernel function kernel_af69ba93bd6747aab0e4a4e452c0a085(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v28 = 1:v17
            v16[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 44
# arguments: #frontier_use_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #level_prev#56 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#24_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30_stored#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#44_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#12 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#55 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24_stored#25, ##G_T#30_stored#32, ##G_T#37_stored#39, ##G_T#44_stored#47, #G_T#24, #G_stored#26, #changed#55, #frontier_alt#5, #frontier_in_dense#7, #unvisited_alt#12, #unvisited_in_dense#14, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
    Finch.@finch_kernel function kernel_67500a46e38247edac4b0879e13d68d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        v17 .= false
        for v28 = 1:v18
            v17[] |= !isequal(v2[v28],v3[v28])
        end
        return v4,v5,v6,v7,v8,v9,v17,v10,v16,v11,v12,v13,v14,v2,v1,v15
    end
end)

# block kernel 45
# arguments: #unvisited_in_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#23 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #unvisited_in_alt#23, level
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_26279fab4d3145ddb04e387c8b57a29d(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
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
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), d1)), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8()))

function bfs(G, source)
    local _init_arg_1, frontier, _init_arg_2, level, _init_arg_3, unvisited, level_idx, _init_arg_6, _frontier_alt_5, _frontier_in_dense_7, _init_arg_13, _unvisited_alt_12, _unvisited_in_dense_14, _init_arg_60, _changed_58, _frontier_0, __G_T_24_found_52, _G_T_24, _init_arg_53, _init_arg_54, __G_T_24_staged_240, _G_stored_26, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _init_arg_57, _changed_55, _level_prev_56, _unvisited_nnz_17, _unvisited_use_dense_15, _unvisited_to_sparse_16, _unvisited_stored_18, _push_pull_cost_27, _push_pull_cost_28, _push_pull_condition_29, _short_circuit_800, __unvisited_alt_12_stored_31, _push_pull_cost_34, _push_pull_cost_35, _push_pull_condition_36, _short_circuit_947, _unvisited_nnz_21, _unvisited_use_dense_19, _unvisited_to_sparse_20, _unvisited_stored_22, _frontier_stored_38, _push_pull_cost_41, _push_pull_cost_42, _push_pull_condition_43, _short_circuit_1357, __unvisited_alt_12_stored_45, _frontier_stored_46, _push_pull_cost_49, _push_pull_cost_50, _push_pull_condition_51, _short_circuit_1506, _frontier_nnz_10, _frontier_use_dense_8, _frontier_to_sparse_9, _frontier_stored_11, _unvisited_in_alt_23
    glam_args = (G, source, )
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, G, source, ) = kernel_e9bd2231d6974d80b40a8d64df11c6d1(G, source, _init_arg_1)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1[]))), Int(_init_arg_1[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    _init_arg_2 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2, G, frontier, ) = kernel_e1f5f7e0ab5a46319429f544202d4ac3(frontier, source, G, _init_arg_2)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_2[]))), Int(_init_arg_2[])))
    _init_arg_2 = glam_release!(_init_arg_2, glam_args)
    _init_arg_3 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_3, G, frontier, level, ) = kernel_088cdc9a53a44603819aff82065d8c46(G, frontier, level, _init_arg_3)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_3[]))), Int(_init_arg_3[])))
    _init_arg_3 = glam_release!(_init_arg_3, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6, G, frontier, level, level_idx, unvisited, ) = kernel_5248dbbeebb54b05a4fe087c68555fd1(frontier, G, level, unvisited, level_idx, _init_arg_6)
    _frontier_alt_5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6[]))), Int(_init_arg_6[])))
    _init_arg_6 = glam_release!(_init_arg_6, glam_args)
    _frontier_in_dense_7 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_13 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_5, _frontier_in_dense_7, _init_arg_13, G, frontier, level, level_idx, ) = kernel_ebce7ac8a3964fa882f30a5bd1ae2aad(unvisited, _frontier_alt_5, G, frontier, level, level_idx, _frontier_in_dense_7, _init_arg_13)
    unvisited = glam_release!(unvisited, glam_args)
    _unvisited_alt_12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13[]))), Int(_init_arg_13[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13[])), Finch.PlusOneVector(Int64[])))
    _init_arg_13 = glam_release!(_init_arg_13, glam_args)
    _unvisited_in_dense_14 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_60 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_5, _frontier_in_dense_7, _init_arg_60, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, ) = kernel_8022b68b18e8495a998cbea8e8700b16(level, _frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, G, frontier, level_idx, _unvisited_in_dense_14, _init_arg_60)
    _init_arg_60 = glam_release!(_init_arg_60, glam_args)
    _changed_58 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_58, _frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, ) = kernel_15bce03ea714447ab330e7ca9c963c30(_frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, _changed_58)
    while _changed_58[]
        _changed_58 = glam_release!(_changed_58, glam_args)
        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
        glam_release!(frontier, glam_args)
        (_frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_134b219cf1124a289af60ca652fa5d43(level, frontier, level_idx, G, _frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, unvisited, _frontier_0, finch_size(level, 0), finch_size(frontier, 0), finch_size(G, 1))
        __G_T_24_found_52 = glam_has_transpose(G, (1, 0,))
        if __G_T_24_found_52[]
            __G_T_24_found_52 = glam_release!(__G_T_24_found_52, glam_args)
            _G_T_24 = glam_transpose(G, (1, 0,))
        else
            __G_T_24_found_52 = glam_release!(__G_T_24_found_52, glam_args)
            _init_arg_53 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_54 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_frontier_alt_5, _frontier_in_dense_7, _init_arg_53, _init_arg_54, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_14bd83ddaac244c6bc2b6d523c706ba0(G, _frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, frontier, level, level_idx, unvisited, _init_arg_53, _init_arg_54)
            _init_arg_53 = glam_release!(_init_arg_53, glam_args)
            _init_arg_54 = glam_release!(_init_arg_54, glam_args)
            _G_T_24 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), finch_size(G, 0), ))
            __G_T_24_staged_240 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
            (_G_T_24, _frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_eca5214e1e1a4f588c28fc2c619f3249(G, _frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, frontier, level, level_idx, unvisited, _G_T_24, __G_T_24_staged_240, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_24_staged_240, 0), finch_size(__G_T_24_staged_240, 1))
            __G_T_24_staged_240 = glam_release!(__G_T_24_staged_240, glam_args)
        end
        _G_stored_26 = glam_dimension_size(G, 1)
        __G_T_24_stored_25 = glam_dimension_size(_G_T_24, 1)
        __G_T_30_stored_32 = glam_dimension_size(_G_T_24, 1)
        __G_T_37_stored_39 = glam_dimension_size(_G_T_24, 1)
        __G_T_44_stored_47 = glam_dimension_size(_G_T_24, 1)
        _init_arg_57 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _init_arg_57, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_254fb8a41d304e2a9502f2f78c49efd6(level, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level_idx, unvisited, _init_arg_57)
        _init_arg_57 = glam_release!(_init_arg_57, glam_args)
        _changed_55 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _changed_55, _frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_212d64001cf244b4a0de9a46cfc71d39(__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, _changed_55)
        while _changed_55[]
            _changed_55 = glam_release!(_changed_55, glam_args)
            _level_prev_56 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(level, 0), ))
            (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_ff9f5b6e9c594ce2a20fe37c54bf8357(level, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level_idx, unvisited, _level_prev_56, finch_size(level, 0))
            if _frontier_in_dense_7[]
                (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_81987d23507f461caed6f71ce1b603de(level, _frontier_alt_5, level_idx, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, unvisited, finch_size(_frontier_alt_5, 0))
                if _unvisited_in_dense_14[]
                    _unvisited_in_dense_14 = glam_release!(_unvisited_in_dense_14, glam_args)
                    unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
                    _unvisited_nnz_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_to_sparse_16, _unvisited_use_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_692fabc4c56c4347a32110146c110314(level, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, G, frontier, level_idx, unvisited, _unvisited_nnz_17, _unvisited_use_dense_15, _unvisited_to_sparse_16, finch_size(level, 0), finch_size(unvisited, 0))
                    _unvisited_nnz_17 = glam_release!(_unvisited_nnz_17, glam_args)
                    if _unvisited_to_sparse_16[]
                        _unvisited_to_sparse_16 = glam_release!(_unvisited_to_sparse_16, glam_args)
                        _unvisited_alt_12 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_use_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_bbc762b329c44ceba196e7a97635b5b2(unvisited, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_use_dense_15, G, frontier, level, level_idx, _unvisited_alt_12, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_16 = glam_release!(_unvisited_to_sparse_16, glam_args)
                    end
                else
                    _unvisited_in_dense_14 = glam_release!(_unvisited_in_dense_14, glam_args)
                    _unvisited_alt_12 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, G, frontier, level, level_idx, unvisited, ) = kernel_f7e1e05cc1734f7b914217bcd24b561d(level, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, G, frontier, level_idx, unvisited, _unvisited_alt_12, finch_size(level, 0))
                    _unvisited_stored_18 = glam_dimension_size(_unvisited_alt_12, 0)
                    _unvisited_use_dense_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_use_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_0e7ec353cb72444cabea35948d0a9119(_unvisited_stored_18, _unvisited_alt_12, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_15)
                    _unvisited_stored_18 = glam_release!(_unvisited_stored_18, glam_args)
                    if _unvisited_use_dense_15[]
                        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_unvisited_alt_12, 0), ))
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_use_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_07ca26a23c8745b2aa01872548097d58(_unvisited_alt_12, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_use_dense_15, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_12, 0))
                    end
                end
                _unvisited_in_dense_14 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, _unvisited_use_dense_15, G, frontier, level, level_idx, unvisited, ) = kernel_be5007dd5d1749b6a9302779b93985f8(_unvisited_use_dense_15, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_14)
                if _unvisited_use_dense_15[]
                    _unvisited_use_dense_15 = glam_release!(_unvisited_use_dense_15, glam_args)
                    _push_pull_cost_27 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                    _push_pull_cost_28 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                    _push_pull_condition_29 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _push_pull_condition_29, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_4dd3d3f7bf3145aab1af3a9d36b9f102(_G_T_24, unvisited, _frontier_alt_5, __G_T_24_stored_25, G, _G_stored_26, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, frontier, level, level_idx, _push_pull_cost_27, _push_pull_cost_28, _push_pull_condition_29)
                    _push_pull_cost_27 = glam_release!(_push_pull_cost_27, glam_args)
                    _push_pull_cost_28 = glam_release!(_push_pull_cost_28, glam_args)
                    if _push_pull_condition_29[]
                        _push_pull_condition_29 = glam_release!(_push_pull_condition_29, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_24, 0), ))
                        _short_circuit_800 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_0, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_fd79a9140e5a494aa23dc7791651caa1(_frontier_alt_5, _G_T_24, unvisited, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_stored_26, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, _frontier_0, _short_circuit_800, finch_size(_frontier_alt_5, 0), finch_size(_G_T_24, 0))
                        _short_circuit_800 = glam_release!(_short_circuit_800, glam_args)
                    else
                        _push_pull_condition_29 = glam_release!(_push_pull_condition_29, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_0, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_8414c784087941e99ff5d00444a4c77a(_frontier_alt_5, G, unvisited, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, frontier, level, level_idx, _frontier_0, finch_size(_frontier_alt_5, 0), finch_size(G, 1))
                    end
                else
                    _unvisited_use_dense_15 = glam_release!(_unvisited_use_dense_15, glam_args)
                    __unvisited_alt_12_stored_31 = glam_dimension_size(_unvisited_alt_12, 0)
                    _push_pull_cost_34 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                    _push_pull_cost_35 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                    _push_pull_condition_36 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _push_pull_condition_36, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_79b10d3ef66340a5909b11be7991f584(_G_T_24, __unvisited_alt_12_stored_31, _frontier_alt_5, __G_T_30_stored_32, G, _G_stored_26, __G_T_24_stored_25, __G_T_37_stored_39, __G_T_44_stored_47, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, frontier, level, level_idx, unvisited, _push_pull_cost_34, _push_pull_cost_35, _push_pull_condition_36)
                    __unvisited_alt_12_stored_31 = glam_release!(__unvisited_alt_12_stored_31, glam_args)
                    _push_pull_cost_34 = glam_release!(_push_pull_cost_34, glam_args)
                    _push_pull_cost_35 = glam_release!(_push_pull_cost_35, glam_args)
                    if _push_pull_condition_36[]
                        _push_pull_condition_36 = glam_release!(_push_pull_condition_36, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_24, 0), ))
                        _short_circuit_947 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_0, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_39c230a06af945cabc4388f204de4482(_frontier_alt_5, _G_T_24, _unvisited_alt_12, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_stored_26, _frontier_in_dense_7, _level_prev_56, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, _frontier_0, _short_circuit_947, finch_size(_frontier_alt_5, 0), finch_size(_G_T_24, 0))
                        _short_circuit_947 = glam_release!(_short_circuit_947, glam_args)
                    else
                        _push_pull_condition_36 = glam_release!(_push_pull_condition_36, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_0, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_fa7e59f4fb6c40fe90d1360c468c4c80(_frontier_alt_5, G, _unvisited_alt_12, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_in_dense_7, _level_prev_56, _unvisited_in_dense_14, frontier, level, level_idx, unvisited, _frontier_0, finch_size(_frontier_alt_5, 0), finch_size(G, 1))
                    end
                end
            else
                (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_3696a90d992d4b20a7bceb13f6e67c63(level, frontier, level_idx, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, unvisited, finch_size(frontier, 0))
                if _unvisited_in_dense_14[]
                    _unvisited_in_dense_14 = glam_release!(_unvisited_in_dense_14, glam_args)
                    unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
                    _unvisited_nnz_21 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_19 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_20 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_to_sparse_20, _unvisited_use_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_692fabc4c56c4347a32110146c110314(level, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, G, frontier, level_idx, unvisited, _unvisited_nnz_21, _unvisited_use_dense_19, _unvisited_to_sparse_20, finch_size(level, 0), finch_size(unvisited, 0))
                    _unvisited_nnz_21 = glam_release!(_unvisited_nnz_21, glam_args)
                    if _unvisited_to_sparse_20[]
                        _unvisited_to_sparse_20 = glam_release!(_unvisited_to_sparse_20, glam_args)
                        _unvisited_alt_12 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_use_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_bbc762b329c44ceba196e7a97635b5b2(unvisited, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_use_dense_19, G, frontier, level, level_idx, _unvisited_alt_12, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_20 = glam_release!(_unvisited_to_sparse_20, glam_args)
                    end
                else
                    _unvisited_in_dense_14 = glam_release!(_unvisited_in_dense_14, glam_args)
                    _unvisited_alt_12 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, G, frontier, level, level_idx, unvisited, ) = kernel_f7e1e05cc1734f7b914217bcd24b561d(level, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, G, frontier, level_idx, unvisited, _unvisited_alt_12, finch_size(level, 0))
                    _unvisited_stored_22 = glam_dimension_size(_unvisited_alt_12, 0)
                    _unvisited_use_dense_19 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_use_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_0e7ec353cb72444cabea35948d0a9119(_unvisited_stored_22, _unvisited_alt_12, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_19)
                    _unvisited_stored_22 = glam_release!(_unvisited_stored_22, glam_args)
                    if _unvisited_use_dense_19[]
                        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_unvisited_alt_12, 0), ))
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_use_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_07ca26a23c8745b2aa01872548097d58(_unvisited_alt_12, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_use_dense_19, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_12, 0))
                    end
                end
                _unvisited_in_dense_14 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, _unvisited_use_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_be5007dd5d1749b6a9302779b93985f8(_unvisited_use_dense_19, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_14)
                if _unvisited_use_dense_19[]
                    _unvisited_use_dense_19 = glam_release!(_unvisited_use_dense_19, glam_args)
                    _frontier_stored_38 = glam_dimension_size(frontier, 0)
                    _push_pull_cost_41 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                    _push_pull_cost_42 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                    _push_pull_condition_43 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _push_pull_condition_43, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_5a5822d411c64dae98ffbfaa0d19d023(_G_T_24, unvisited, _frontier_stored_38, __G_T_37_stored_39, G, _G_stored_26, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_44_stored_47, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, frontier, level, level_idx, _push_pull_cost_41, _push_pull_cost_42, _push_pull_condition_43)
                    _frontier_stored_38 = glam_release!(_frontier_stored_38, glam_args)
                    _push_pull_cost_41 = glam_release!(_push_pull_cost_41, glam_args)
                    _push_pull_cost_42 = glam_release!(_push_pull_cost_42, glam_args)
                    if _push_pull_condition_43[]
                        _push_pull_condition_43 = glam_release!(_push_pull_condition_43, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_24, 0), ))
                        _short_circuit_1357 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_0, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_752fb0a464a648f39165d18416ecb1b8(frontier, _G_T_24, unvisited, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, level, level_idx, _frontier_0, _short_circuit_1357, finch_size(frontier, 0), finch_size(_G_T_24, 0))
                        _short_circuit_1357 = glam_release!(_short_circuit_1357, glam_args)
                    else
                        _push_pull_condition_43 = glam_release!(_push_pull_condition_43, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_0, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_a8b0df20ab864fc49ad6bf5eeff69891(frontier, G, unvisited, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, level, level_idx, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                    end
                else
                    _unvisited_use_dense_19 = glam_release!(_unvisited_use_dense_19, glam_args)
                    __unvisited_alt_12_stored_45 = glam_dimension_size(_unvisited_alt_12, 0)
                    _frontier_stored_46 = glam_dimension_size(frontier, 0)
                    _push_pull_cost_49 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                    _push_pull_cost_50 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                    _push_pull_condition_51 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _push_pull_condition_51, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_42b6b98fd3404514a6af532ec367cc19(_G_T_24, __unvisited_alt_12_stored_45, _frontier_stored_46, __G_T_44_stored_47, G, _G_stored_26, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, frontier, level, level_idx, unvisited, _push_pull_cost_49, _push_pull_cost_50, _push_pull_condition_51)
                    __unvisited_alt_12_stored_45 = glam_release!(__unvisited_alt_12_stored_45, glam_args)
                    _frontier_stored_46 = glam_release!(_frontier_stored_46, glam_args)
                    _push_pull_cost_49 = glam_release!(_push_pull_cost_49, glam_args)
                    _push_pull_cost_50 = glam_release!(_push_pull_cost_50, glam_args)
                    if _push_pull_condition_51[]
                        _push_pull_condition_51 = glam_release!(_push_pull_condition_51, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_24, 0), ))
                        _short_circuit_1506 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_0, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_e3011852a9834bad9920f51ad632cfe9(frontier, _G_T_24, _unvisited_alt_12, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_in_dense_14, G, level, level_idx, unvisited, _frontier_0, _short_circuit_1506, finch_size(frontier, 0), finch_size(_G_T_24, 0))
                        _short_circuit_1506 = glam_release!(_short_circuit_1506, glam_args)
                    else
                        _push_pull_condition_51 = glam_release!(_push_pull_condition_51, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_0, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_fa2c0253aba64f67a8e36616a69f4e4c(frontier, G, _unvisited_alt_12, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_in_dense_7, _level_prev_56, _unvisited_in_dense_14, level, level_idx, unvisited, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                    end
                end
            end
            if _frontier_in_dense_7[]
                _frontier_in_dense_7 = glam_release!(_frontier_in_dense_7, glam_args)
                _frontier_alt_5 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_0, 0), ))
                _frontier_nnz_10 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _frontier_use_dense_8 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_9 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_to_sparse_9, _frontier_use_dense_8, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_5dd3262d8396461591fd481afd18f7d5(_frontier_0, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, _frontier_alt_5, _frontier_nnz_10, _frontier_use_dense_8, _frontier_to_sparse_9, finch_size(_frontier_0, 0), finch_size(_frontier_alt_5, 0))
                _frontier_0 = glam_release!(_frontier_0, glam_args)
                _frontier_nnz_10 = glam_release!(_frontier_nnz_10, glam_args)
                if _frontier_to_sparse_9[]
                    _frontier_to_sparse_9 = glam_release!(_frontier_to_sparse_9, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_5, 0), ))
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_use_dense_8, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_04989e787e85450d8b19e9ea012a1be0(_frontier_alt_5, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_use_dense_8, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_5, 0))
                else
                    _frontier_to_sparse_9 = glam_release!(_frontier_to_sparse_9, glam_args)
                end
            else
                _frontier_in_dense_7 = glam_release!(_frontier_in_dense_7, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_0, _frontier_alt_5, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_a6482d38767248b197381859288b2812(_frontier_0, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, level, level_idx, unvisited, frontier, finch_size(_frontier_0, 0))
                _frontier_stored_11 = glam_dimension_size(frontier, 0)
                _frontier_use_dense_8 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_0, _frontier_alt_5, _frontier_use_dense_8, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_6ecd0f1caf1d40e38a223c8abb533bc2(_frontier_stored_11, frontier, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_0, _frontier_alt_5, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, level, level_idx, unvisited, _frontier_use_dense_8)
                _frontier_stored_11 = glam_release!(_frontier_stored_11, glam_args)
                if _frontier_use_dense_8[]
                    _frontier_alt_5 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_0, 0), ))
                    (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _frontier_use_dense_8, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_af69ba93bd6747aab0e4a4e452c0a085(_frontier_0, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_use_dense_8, _level_prev_56, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, _frontier_alt_5, finch_size(_frontier_0, 0))
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                end
            end
            _frontier_in_dense_7 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _changed_55 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _changed_55, _frontier_alt_5, _frontier_in_dense_7, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, level, level_idx, unvisited, ) = kernel_67500a46e38247edac4b0879e13d68d5(_frontier_use_dense_8, level_idx, level, _level_prev_56, __G_T_24_stored_25, __G_T_30_stored_32, __G_T_37_stored_39, __G_T_44_stored_47, _G_T_24, _G_stored_26, _frontier_alt_5, _unvisited_alt_12, _unvisited_in_dense_14, G, frontier, unvisited, _frontier_in_dense_7, _changed_55, finch_size(level, 0))
            _frontier_use_dense_8 = glam_release!(_frontier_use_dense_8, glam_args)
            _level_prev_56 = glam_release!(_level_prev_56, glam_args)
        end
        _changed_55 = glam_release!(_changed_55, glam_args)
        break
    end
    _changed_58 = glam_release!(_changed_58, glam_args)
    _frontier_alt_5 = glam_release!(_frontier_alt_5, glam_args)
    _unvisited_alt_12 = glam_release!(_unvisited_alt_12, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_7[]
        _frontier_in_dense_7 = glam_release!(_frontier_in_dense_7, glam_args)
    else
        _frontier_in_dense_7 = glam_release!(_frontier_in_dense_7, glam_args)
    end
    _unvisited_in_alt_23 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_unvisited_in_alt_23, level, ) = kernel_26279fab4d3145ddb04e387c8b57a29d(_unvisited_in_dense_14, level, _unvisited_in_alt_23)
    _unvisited_in_dense_14 = glam_release!(_unvisited_in_dense_14, glam_args)
    if _unvisited_in_alt_23[]
        _unvisited_in_alt_23 = glam_release!(_unvisited_in_alt_23, glam_args)
    else
        _unvisited_in_alt_23 = glam_release!(_unvisited_in_alt_23, glam_args)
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
