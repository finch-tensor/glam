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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#421 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#421, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f5fba3fb89ab42bba1a1b37b4d04a8c6(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#422 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#422, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f25a020084e842c9807d8d8fa2e88a73(v0,v1,v2,v3)
        v0[identity(v1[] + 1)] := true
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v2,v0
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#423 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#423, G, frontier, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_8d77e8f1c7fb4dcc9264113687a5bf1f(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v0,v1,v2
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#427 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#427, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = 1
    Finch.@finch_kernel function kernel_8630f3a1e984427cb7da90aacd6e3609(v0,v1,v2,v3,v4,v5,v6,v7)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#434 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#426, #frontier_in_dense#428, #init_arg#434, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_9b2b742303be453fb1b140a2bf6caf84(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= false
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v7,v8,v2,v3,v4,v5,v6
    end
end)

# block kernel 5
# arguments: #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_833e2969d6174c3a9c4701ec81d0b4f0(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v8,v3,v4,v5,v6,v7
    end
end)

# block kernel 6
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, nonempty, unvisited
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
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_1fde15b3740b40ceb273fe8969d04e3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v18)
        for v19 = 1:v12
            v0[v19] |= (v1[v19] * v2[])
        end
        v8 .= false
        for v20 = 1:v11
            v8[v20] <<Finch.initwrite(false)>>= isequal(v0[v20],0)
        end
        v9 .= false
        for v21 = 1:v12
            if !isequal(v1[v21],false)
                for v22 = 1:v14
                    if !isequal(Finch.and(Finch.and(v1[v21],v3[v22,v21]),v8[v22]),false)
                        v9[v22] |= Finch.and(Finch.and(v1[v21],v3[v22,v21]),v8[v22])
                    end
                end
            end
        end
        v2[] += 1
        v10 .= false
        for v23 = 1:v18
            v10[] |= v9[v23]
        end
        return v4,v5,v6,v7,v3,v9,v0,v2,v10,v8
    end
end)

# block kernel 7
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#445_staged#610 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#445, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_8a97b62fd5db4ba697e85aa6c5f90f78(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21,v22)
        v11 .= false
        for v23 = 1:v12
            for v24 = 1:v13
                if !isequal(v0[v24,v23],false)
                    v11[v23,v24] <<Finch.initwrite(false)>>= v0[v24,v23]
                end
            end
        end
        v10 .= false
        for v25 = 1:v21
            for v26 = 1:v22
                if !isequal(v11[v26,v25],false)
                    v10[v26,v25] <<Finch.initwrite(false)>>= v11[v26,v25]
                end
            end
        end
        return v10,v1,v2,v3,v4,v0,v5,v6,v7,v8,v9
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_fc1ba851139e4c0892ce8a44f456d056(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        for v24 = 1:v16
            v0[v24] |= (v1[v24] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v0,v2,v14
    end
end)

# block kernel 9
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz#438 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#436 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#437 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_to_sparse#437, #unvisited_use_dense#436, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_5659c3dddf4e42b494ffdfbe447857b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v25)
        v13 .= false
        for v26 = 1:v17
            v13[v26] <<Finch.initwrite(false)>>= isequal(v0[v26],0)
        end
        v14 .= 0
        for v27 = 1:v25
            v14[] += !isequal(v13[v27],false)
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > (0.01 * finch_size(v13,0)))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v15,v10,v11,v0,v12,v13
    end
end)

# block kernel 10
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#436 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_use_dense#436, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_f0d60ac69aad4d3690d80ad7312a54dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v24 = 1:v15
            if !isequal(v0[v24],false)
                v14[v24] <<Finch.initwrite(false)>>= v0[v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v14,v9,v10,v11,v12,v13,v0
    end
end)

# block kernel 11
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_ecc5ef7675994ae49f942d40c7f5fd5d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v23 = 1:v14
            if !isequal(isequal(v0[v23],0),false)
                v13[v23] <<Finch.initwrite(false)>>= isequal(v0[v23],0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v13,v9,v10,v0,v11,v12
    end
end)

# block kernel 12
# arguments: #unvisited_stored#439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#436 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_use_dense#436, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_53975ae01631430cab98725cc38e4b14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v15,v10,v11,v12,v13,v14
    end
end)

# block kernel 13
# arguments: #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#436 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_use_dense#436, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_b1f086a6022d4b408d17ea58b8335e1d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v24 = 1:v15
            v14[v24] <<Finch.initwrite(false)>>= v0[v24]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 14
# arguments: #unvisited_use_dense#436 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, #unvisited_use_dense#436, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5ff60f8f277049ba8124f884eae7a385(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v15,v0,v10,v11,v12,v13,v14
    end
end)

# block kernel 15
# arguments: #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#450 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #push_pull_condition#450, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1051b4fc8661432bb319833350c7c7c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v3,v6,v7,v8,v0,v5,v2,v9,v17,v10,v11,v4,v12,v13,v14,v1
    end
end)

# block kernel 16
# arguments: #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#1020 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier#420, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_742f899fced4435bb8011add09bd1b48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= false
        for v27 = 1:v18
            if !isequal(v2[v27],false)
                v16 .= false
                for v28 = 1:v17
                    v16[] |= Finch.and(Finch.and(v0[v28],v1[v28,v27]),v2[v27])
                end
                if !isequal(v16[],false)
                    v15[v27] |= v16[]
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v15,v0,v8,v9,v10,v11,v12,v13,v14,v2
    end
end)

# block kernel 17
# arguments: #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier#420, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_fc18b9a4df1c41239f38fef5bd7e2a0c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= false
        for v26 = 1:v16
            if !isequal(v0[v26],false)
                for v27 = 1:v18
                    if !isequal(Finch.and(Finch.and(v0[v26],v1[v27,v26]),v2[v27]),false)
                        v15[v27] |= Finch.and(Finch.and(v0[v26],v1[v27,v26]),v2[v27])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v15,v0,v9,v10,v11,v1,v12,v13,v14,v2
    end
end)

# block kernel 18
# arguments: #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#433_stored#452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #push_pull_condition#457, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_66f9e3417fa248ae87d6323f5ec5e891(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v6,v3,v7,v8,v0,v5,v2,v9,v18,v10,v11,v4,v12,v13,v14,v15
    end
end)

# block kernel 19
# arguments: #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#1158 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier#420, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_60f2729447c34ebfb805831ced48f8a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= false
        for v27 = 1:v18
            if !isequal(v2[v27],false)
                v16 .= false
                for v28 = 1:v17
                    v16[] |= Finch.and(Finch.and(v0[v28],v1[v28,v27]),v2[v27])
                end
                if !isequal(v16[],false)
                    v15[v27] |= v16[]
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v15,v0,v8,v2,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 20
# arguments: #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier#420, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d8070de061404c7dbc971158c56e7bd8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= false
        for v26 = 1:v16
            if !isequal(v0[v26],false)
                for v27 = 1:v18
                    if !isequal(Finch.and(Finch.and(v0[v26],v1[v27,v26]),v2[Finch.follow(v27)]),false)
                        v15[v27] |= Finch.and(Finch.and(v0[v26],v1[v27,v26]),v2[Finch.follow(v27)])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v15,v0,v9,v2,v10,v1,v11,v12,v13,v14
    end
end)

# block kernel 21
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_9f42594c6d5642c3b2bcdb254a24c4ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        for v24 = 1:v16
            v0[v24] |= (v1[v24] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v0,v2,v14
    end
end)

# block kernel 22
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz#442 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#440 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#441 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_to_sparse#441, #unvisited_use_dense#440, G, frontier, level, level_idx, unvisited
# reuses kernel_5659c3dddf4e42b494ffdfbe447857b8

# block kernel 23
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#440 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_use_dense#440, G, frontier, level, level_idx, unvisited
# reuses kernel_f0d60ac69aad4d3690d80ad7312a54dd

# block kernel 24
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, G, frontier, level, level_idx, unvisited
# reuses kernel_ecc5ef7675994ae49f942d40c7f5fd5d

# block kernel 25
# arguments: #unvisited_stored#443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#440 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_use_dense#440, G, frontier, level, level_idx, unvisited
# reuses kernel_53975ae01631430cab98725cc38e4b14

# block kernel 26
# arguments: #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#440 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_use_dense#440, G, frontier, level, level_idx, unvisited
# reuses kernel_b1f086a6022d4b408d17ea58b8335e1d

# block kernel 27
# arguments: #unvisited_use_dense#440 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, #unvisited_use_dense#440, G, frontier, level, level_idx, unvisited
# reuses kernel_5ff60f8f277049ba8124f884eae7a385

# block kernel 28
# arguments: #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#463 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#464 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #push_pull_condition#464, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5c81c486e655400083d7b5014409bc8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v6,v7,v3,v8,v0,v5,v9,v10,v18,v11,v12,v4,v13,v14,v15,v1
    end
end)

# block kernel 29
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#1541 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier#420, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_35255e4913c24f63aaf8dc6bf106fd18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= false
        for v27 = 1:v18
            if !isequal(v2[v27],false)
                v16 .= false
                for v28 = 1:v17
                    v16[] |= Finch.and(Finch.and(v0[Finch.follow(v28)],v1[v28,v27]),v2[v27])
                end
                if !isequal(v16[],false)
                    v15[v27] |= v16[]
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v15,v8,v9,v10,v11,v12,v0,v13,v14,v2
    end
end)

# block kernel 30
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier#420, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_b4ae8830585f4c7fa7c2187f5f63a0ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= false
        for v26 = 1:v16
            if !isequal(v0[v26],false)
                for v27 = 1:v18
                    if !isequal(Finch.and(Finch.and(v0[v26],v1[v27,v26]),v2[v27]),false)
                        v15[v27] |= Finch.and(Finch.and(v0[v26],v1[v27,v26]),v2[v27])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v1,v0,v13,v14,v2
    end
end)

# block kernel 31
# arguments: #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#433_stored#466 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#472 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #push_pull_condition#472, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d34da69be69249208f5ad9d5b98bdb37(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v6,v7,v8,v3,v0,v5,v9,v10,v19,v11,v12,v4,v13,v14,v15,v16
    end
end)

# block kernel 32
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#1681 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier#420, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_f237ff94d4c84fa1a8a913b9abba2dd0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= false
        for v27 = 1:v18
            if !isequal(v2[v27],false)
                v16 .= false
                for v28 = 1:v17
                    v16[] |= Finch.and(Finch.and(v0[Finch.follow(v28)],v1[v28,v27]),v2[v27])
                end
                if !isequal(v16[],false)
                    v15[v27] |= v16[]
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v15,v8,v9,v2,v10,v11,v0,v12,v13,v14
    end
end)

# block kernel 33
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier#420, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_e934fe958f5549d19131964862adbab0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= false
        for v26 = 1:v16
            if !isequal(v0[v26],false)
                for v27 = 1:v18
                    if !isequal(Finch.and(Finch.and(v0[v26],v1[v27,v26]),v2[Finch.follow(v27)]),false)
                        v15[v27] |= Finch.and(Finch.and(v0[v26],v1[v27,v26]),v2[Finch.follow(v27)])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v15,v9,v10,v2,v11,v1,v0,v12,v13,v14
    end
end)

# block kernel 34
# arguments: #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#431 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#429 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#430 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_to_sparse#430, #frontier_use_dense#429, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_752209edb70c4103a2115e5604206262(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v27)
        v14 .= false
        for v28 = 1:v18
            v14[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        v15 .= 0
        for v29 = 1:v27
            v15[] += !isequal(v14[v29],false)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > (0.01 * finch_size(v14,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v1,v2,v3,v4,v5,v6,v14,v17,v16,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 35
# arguments: #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#429 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_use_dense#429, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_ed28ee2cc7664151a98827f833df1c03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v24 = 1:v15
            if !isequal(v0[v24],false)
                v14[v24] <<Finch.initwrite(false)>>= v0[v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

# block kernel 36
# arguments: #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier#420, #frontier_alt#426, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_49647b6324f64963986a1400426d8ecd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v25 = 1:v15
            if !isequal(v0[v25],false)
                v14[v25] <<Finch.initwrite(false)>>= v0[v25]
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

# block kernel 37
# arguments: #frontier_stored#432 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#429 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier#420, #frontier_alt#426, #frontier_use_dense#429, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7428c42c1b8b42ff9238205618f0366b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v1,v13,v14,v15
    end
end)

# block kernel 38
# arguments: #frontier#420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#429 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_use_dense#429, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_c3553e5e1bd34c5c9d801ad583f26bb9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v26 = 1:v16
            v15[v26] <<Finch.initwrite(false)>>= v0[v26]
        end
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 39
# arguments: #frontier_use_dense#429 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #frontier_use_dense#429, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1fe1aa711e5448a5b601ff3c5dcd3d56(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v15,v0,v9,v10,v11,v12,v13,v1,v14
    end
end)

# block kernel 40
# arguments: #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
    Finch.@finch_kernel function kernel_b735b29b32a6472c9e2a72b46e37b330(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v25 = 1:v16
            v15[] |= v0[v25]
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v15,v14
    end
end)

# block kernel 41
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#445_stored#446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#451_stored#453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#458_stored#460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#465_stored#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#445 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#428 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#433 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#445_stored#446, ##G_T#451_stored#453, ##G_T#458_stored#460, ##G_T#465_stored#468, #G_T#445, #G_stored#447, #frontier_alt#426, #frontier_in_dense#428, #unvisited_alt#433, #unvisited_in_dense#435, G, frontier, level, level_idx, nonempty, unvisited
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
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
    Finch.@finch_kernel function kernel_00f57e0c2cdb4833a9c1435d75ceca83(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v25 = 1:v16
            v15[] |= v0[v25]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v15,v14
    end
end)

# block kernel 42
# arguments: #unvisited_in_dense#435 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#444 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #unvisited_in_alt#444, level
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_34a51e08e3204e84abf375774fdfec3d(v0,v1,v2)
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
glam_alloc_7() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7()))

function bfs(G, source)
    local _init_arg_421, frontier, _init_arg_422, level, _init_arg_423, unvisited, level_idx, nonempty, _init_arg_427, _frontier_alt_426, _frontier_in_dense_428, _init_arg_434, _unvisited_alt_433, _unvisited_in_dense_435, _frontier_420, __G_T_445_found_473, _G_T_445, __G_T_445_staged_610, _G_stored_447, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _unvisited_nnz_438, _unvisited_use_dense_436, _unvisited_to_sparse_437, _unvisited_stored_439, _push_pull_cost_448, _push_pull_cost_449, _push_pull_condition_450, _short_circuit_1020, __unvisited_alt_433_stored_452, _push_pull_cost_455, _push_pull_cost_456, _push_pull_condition_457, _short_circuit_1158, _unvisited_nnz_442, _unvisited_use_dense_440, _unvisited_to_sparse_441, _unvisited_stored_443, _frontier_stored_459, _push_pull_cost_462, _push_pull_cost_463, _push_pull_condition_464, _short_circuit_1541, __unvisited_alt_433_stored_466, _frontier_stored_467, _push_pull_cost_470, _push_pull_cost_471, _push_pull_condition_472, _short_circuit_1681, _frontier_nnz_431, _frontier_use_dense_429, _frontier_to_sparse_430, _frontier_stored_432, _unvisited_in_alt_444
    glam_args = (G, source, )
    _init_arg_421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_421, G, source, ) = kernel_f5fba3fb89ab42bba1a1b37b4d04a8c6(G, source, _init_arg_421)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_421[]))), Int(_init_arg_421[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_421[])), Finch.PlusOneVector(Int64[])))
    _init_arg_421 = glam_release!(_init_arg_421, glam_args)
    _init_arg_422 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_422, G, frontier, ) = kernel_f25a020084e842c9807d8d8fa2e88a73(frontier, source, G, _init_arg_422)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_422[]))), Int(_init_arg_422[])))
    _init_arg_422 = glam_release!(_init_arg_422, glam_args)
    _init_arg_423 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_423, G, frontier, level, ) = kernel_8d77e8f1c7fb4dcc9264113687a5bf1f(G, frontier, level, _init_arg_423)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_423[]))), Int(_init_arg_423[])))
    _init_arg_423 = glam_release!(_init_arg_423, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_427 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_427, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_8630f3a1e984427cb7da90aacd6e3609(frontier, G, level, unvisited, level_idx, nonempty, _init_arg_427, finch_size(frontier, 0))
    _frontier_alt_426 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_427[]))), Int(_init_arg_427[])))
    _init_arg_427 = glam_release!(_init_arg_427, glam_args)
    _frontier_in_dense_428 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_434 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_426, _frontier_in_dense_428, _init_arg_434, G, frontier, level, level_idx, nonempty, ) = kernel_9b2b742303be453fb1b140a2bf6caf84(unvisited, _frontier_alt_426, G, frontier, level, level_idx, nonempty, _frontier_in_dense_428, _init_arg_434)
    unvisited = glam_release!(unvisited, glam_args)
    _unvisited_alt_433 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_434[]))), Int(_init_arg_434[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_434[])), Finch.PlusOneVector(Int64[])))
    _init_arg_434 = glam_release!(_init_arg_434, glam_args)
    _unvisited_in_dense_435 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, nonempty, ) = kernel_833e2969d6174c3a9c4701ec81d0b4f0(_frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, G, frontier, level, level_idx, nonempty, _unvisited_in_dense_435)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
        _frontier_420 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
        nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        glam_release!(frontier, glam_args)
        (_frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_1fde15b3740b40ceb273fe8969d04e3a(level, frontier, level_idx, G, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, unvisited, _frontier_420, nonempty, finch_size(level, 0), finch_size(frontier, 0), finch_size(G, 1), finch_size(_frontier_420, 0))
        __G_T_445_found_473 = glam_has_transpose(G, (1, 0,))
        if __G_T_445_found_473[]
            __G_T_445_found_473 = glam_release!(__G_T_445_found_473, glam_args)
            _G_T_445 = glam_transpose(G, (1, 0,))
        else
            __G_T_445_found_473 = glam_release!(__G_T_445_found_473, glam_args)
            _G_T_445 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), finch_size(G, 0), ))
            __G_T_445_staged_610 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
            (_G_T_445, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_8a97b62fd5db4ba697e85aa6c5f90f78(G, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, frontier, level, level_idx, nonempty, unvisited, _G_T_445, __G_T_445_staged_610, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_445_staged_610, 0), finch_size(__G_T_445_staged_610, 1))
            __G_T_445_staged_610 = glam_release!(__G_T_445_staged_610, glam_args)
        end
        _G_stored_447 = glam_dimension_size(G, 1)
        __G_T_445_stored_446 = glam_dimension_size(_G_T_445, 1)
        __G_T_451_stored_453 = glam_dimension_size(_G_T_445, 1)
        __G_T_458_stored_460 = glam_dimension_size(_G_T_445, 1)
        __G_T_465_stored_468 = glam_dimension_size(_G_T_445, 1)
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_428[]
                (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_fc1ba851139e4c0892ce8a44f456d056(level, _frontier_alt_426, level_idx, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, unvisited, finch_size(_frontier_alt_426, 0))
                if _unvisited_in_dense_435[]
                    _unvisited_in_dense_435 = glam_release!(_unvisited_in_dense_435, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
                    _unvisited_nnz_438 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_436 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_437 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_to_sparse_437, _unvisited_use_dense_436, G, frontier, level, level_idx, unvisited, ) = kernel_5659c3dddf4e42b494ffdfbe447857b8(level, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, G, frontier, level_idx, unvisited, _unvisited_nnz_438, _unvisited_use_dense_436, _unvisited_to_sparse_437, finch_size(level, 0), finch_size(unvisited, 0))
                    _unvisited_nnz_438 = glam_release!(_unvisited_nnz_438, glam_args)
                    if _unvisited_to_sparse_437[]
                        _unvisited_to_sparse_437 = glam_release!(_unvisited_to_sparse_437, glam_args)
                        _unvisited_alt_433 = glam_release!(_unvisited_alt_433, glam_args)
                        _unvisited_alt_433 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_use_dense_436, G, frontier, level, level_idx, unvisited, ) = kernel_f0d60ac69aad4d3690d80ad7312a54dd(unvisited, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_use_dense_436, G, frontier, level, level_idx, _unvisited_alt_433, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_437 = glam_release!(_unvisited_to_sparse_437, glam_args)
                    end
                else
                    _unvisited_in_dense_435 = glam_release!(_unvisited_in_dense_435, glam_args)
                    _unvisited_alt_433 = glam_release!(_unvisited_alt_433, glam_args)
                    _unvisited_alt_433 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, G, frontier, level, level_idx, unvisited, ) = kernel_ecc5ef7675994ae49f942d40c7f5fd5d(level, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, G, frontier, level_idx, unvisited, _unvisited_alt_433, finch_size(level, 0))
                    _unvisited_stored_439 = glam_dimension_size(_unvisited_alt_433, 0)
                    _unvisited_use_dense_436 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_use_dense_436, G, frontier, level, level_idx, unvisited, ) = kernel_53975ae01631430cab98725cc38e4b14(_unvisited_stored_439, _unvisited_alt_433, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_436)
                    _unvisited_stored_439 = glam_release!(_unvisited_stored_439, glam_args)
                    if _unvisited_use_dense_436[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_unvisited_alt_433, 0), ))
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_use_dense_436, G, frontier, level, level_idx, unvisited, ) = kernel_b1f086a6022d4b408d17ea58b8335e1d(_unvisited_alt_433, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_use_dense_436, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_433, 0))
                    end
                end
                _unvisited_in_dense_435 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, _unvisited_use_dense_436, G, frontier, level, level_idx, unvisited, ) = kernel_5ff60f8f277049ba8124f884eae7a385(_unvisited_use_dense_436, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_435)
                if _unvisited_use_dense_436[]
                    _unvisited_use_dense_436 = glam_release!(_unvisited_use_dense_436, glam_args)
                    _push_pull_cost_448 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
                    _push_pull_cost_449 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
                    _push_pull_condition_450 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _push_pull_condition_450, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_1051b4fc8661432bb319833350c7c7c4(_G_T_445, unvisited, _frontier_alt_426, __G_T_445_stored_446, G, _G_stored_447, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, frontier, level, level_idx, _push_pull_cost_448, _push_pull_cost_449, _push_pull_condition_450)
                    _push_pull_cost_448 = glam_release!(_push_pull_cost_448, glam_args)
                    _push_pull_cost_449 = glam_release!(_push_pull_cost_449, glam_args)
                    if _push_pull_condition_450[]
                        _push_pull_condition_450 = glam_release!(_push_pull_condition_450, glam_args)
                        _frontier_420 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_445, 0), ))
                        _short_circuit_1020 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_420, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_742f899fced4435bb8011add09bd1b48(_frontier_alt_426, _G_T_445, unvisited, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_stored_447, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, _frontier_420, _short_circuit_1020, finch_size(_frontier_alt_426, 0), finch_size(_G_T_445, 0))
                        _short_circuit_1020 = glam_release!(_short_circuit_1020, glam_args)
                    else
                        _push_pull_condition_450 = glam_release!(_push_pull_condition_450, glam_args)
                        _frontier_420 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_420, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_fc18b9a4df1c41239f38fef5bd7e2a0c(_frontier_alt_426, G, unvisited, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, frontier, level, level_idx, _frontier_420, finch_size(_frontier_alt_426, 0), finch_size(G, 1))
                    end
                else
                    _unvisited_use_dense_436 = glam_release!(_unvisited_use_dense_436, glam_args)
                    __unvisited_alt_433_stored_452 = glam_dimension_size(_unvisited_alt_433, 0)
                    _push_pull_cost_455 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
                    _push_pull_cost_456 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
                    _push_pull_condition_457 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _push_pull_condition_457, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_66f9e3417fa248ae87d6323f5ec5e891(_G_T_445, __unvisited_alt_433_stored_452, _frontier_alt_426, __G_T_451_stored_453, G, _G_stored_447, __G_T_445_stored_446, __G_T_458_stored_460, __G_T_465_stored_468, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, frontier, level, level_idx, unvisited, _push_pull_cost_455, _push_pull_cost_456, _push_pull_condition_457)
                    __unvisited_alt_433_stored_452 = glam_release!(__unvisited_alt_433_stored_452, glam_args)
                    _push_pull_cost_455 = glam_release!(_push_pull_cost_455, glam_args)
                    _push_pull_cost_456 = glam_release!(_push_pull_cost_456, glam_args)
                    if _push_pull_condition_457[]
                        _push_pull_condition_457 = glam_release!(_push_pull_condition_457, glam_args)
                        _frontier_420 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_445, 0), ))
                        _short_circuit_1158 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_420, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_60f2729447c34ebfb805831ced48f8a1(_frontier_alt_426, _G_T_445, _unvisited_alt_433, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_stored_447, _frontier_in_dense_428, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, _frontier_420, _short_circuit_1158, finch_size(_frontier_alt_426, 0), finch_size(_G_T_445, 0))
                        _short_circuit_1158 = glam_release!(_short_circuit_1158, glam_args)
                    else
                        _push_pull_condition_457 = glam_release!(_push_pull_condition_457, glam_args)
                        _frontier_420 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_420, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_d8070de061404c7dbc971158c56e7bd8(_frontier_alt_426, G, _unvisited_alt_433, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_in_dense_428, _unvisited_in_dense_435, frontier, level, level_idx, unvisited, _frontier_420, finch_size(_frontier_alt_426, 0), finch_size(G, 1))
                    end
                end
            else
                (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_9f42594c6d5642c3b2bcdb254a24c4ac(level, frontier, level_idx, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, unvisited, finch_size(frontier, 0))
                if _unvisited_in_dense_435[]
                    _unvisited_in_dense_435 = glam_release!(_unvisited_in_dense_435, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
                    _unvisited_nnz_442 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_440 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_441 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_to_sparse_441, _unvisited_use_dense_440, G, frontier, level, level_idx, unvisited, ) = kernel_5659c3dddf4e42b494ffdfbe447857b8(level, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, G, frontier, level_idx, unvisited, _unvisited_nnz_442, _unvisited_use_dense_440, _unvisited_to_sparse_441, finch_size(level, 0), finch_size(unvisited, 0))
                    _unvisited_nnz_442 = glam_release!(_unvisited_nnz_442, glam_args)
                    if _unvisited_to_sparse_441[]
                        _unvisited_to_sparse_441 = glam_release!(_unvisited_to_sparse_441, glam_args)
                        _unvisited_alt_433 = glam_release!(_unvisited_alt_433, glam_args)
                        _unvisited_alt_433 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_use_dense_440, G, frontier, level, level_idx, unvisited, ) = kernel_f0d60ac69aad4d3690d80ad7312a54dd(unvisited, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_use_dense_440, G, frontier, level, level_idx, _unvisited_alt_433, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_441 = glam_release!(_unvisited_to_sparse_441, glam_args)
                    end
                else
                    _unvisited_in_dense_435 = glam_release!(_unvisited_in_dense_435, glam_args)
                    _unvisited_alt_433 = glam_release!(_unvisited_alt_433, glam_args)
                    _unvisited_alt_433 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, G, frontier, level, level_idx, unvisited, ) = kernel_ecc5ef7675994ae49f942d40c7f5fd5d(level, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, G, frontier, level_idx, unvisited, _unvisited_alt_433, finch_size(level, 0))
                    _unvisited_stored_443 = glam_dimension_size(_unvisited_alt_433, 0)
                    _unvisited_use_dense_440 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_use_dense_440, G, frontier, level, level_idx, unvisited, ) = kernel_53975ae01631430cab98725cc38e4b14(_unvisited_stored_443, _unvisited_alt_433, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_440)
                    _unvisited_stored_443 = glam_release!(_unvisited_stored_443, glam_args)
                    if _unvisited_use_dense_440[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_unvisited_alt_433, 0), ))
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_use_dense_440, G, frontier, level, level_idx, unvisited, ) = kernel_b1f086a6022d4b408d17ea58b8335e1d(_unvisited_alt_433, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_use_dense_440, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_433, 0))
                    end
                end
                _unvisited_in_dense_435 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, _unvisited_use_dense_440, G, frontier, level, level_idx, unvisited, ) = kernel_5ff60f8f277049ba8124f884eae7a385(_unvisited_use_dense_440, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_435)
                if _unvisited_use_dense_440[]
                    _unvisited_use_dense_440 = glam_release!(_unvisited_use_dense_440, glam_args)
                    _frontier_stored_459 = glam_dimension_size(frontier, 0)
                    _push_pull_cost_462 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
                    _push_pull_cost_463 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
                    _push_pull_condition_464 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _push_pull_condition_464, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_5c81c486e655400083d7b5014409bc8b(_G_T_445, unvisited, _frontier_stored_459, __G_T_458_stored_460, G, _G_stored_447, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_465_stored_468, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, frontier, level, level_idx, _push_pull_cost_462, _push_pull_cost_463, _push_pull_condition_464)
                    _frontier_stored_459 = glam_release!(_frontier_stored_459, glam_args)
                    _push_pull_cost_462 = glam_release!(_push_pull_cost_462, glam_args)
                    _push_pull_cost_463 = glam_release!(_push_pull_cost_463, glam_args)
                    if _push_pull_condition_464[]
                        _push_pull_condition_464 = glam_release!(_push_pull_condition_464, glam_args)
                        _frontier_420 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_445, 0), ))
                        _short_circuit_1541 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_420, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_35255e4913c24f63aaf8dc6bf106fd18(frontier, _G_T_445, unvisited, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, level, level_idx, _frontier_420, _short_circuit_1541, finch_size(frontier, 0), finch_size(_G_T_445, 0))
                        _short_circuit_1541 = glam_release!(_short_circuit_1541, glam_args)
                    else
                        _push_pull_condition_464 = glam_release!(_push_pull_condition_464, glam_args)
                        _frontier_420 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_420, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_b4ae8830585f4c7fa7c2187f5f63a0ad(frontier, G, unvisited, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, level, level_idx, _frontier_420, finch_size(frontier, 0), finch_size(G, 1))
                    end
                else
                    _unvisited_use_dense_440 = glam_release!(_unvisited_use_dense_440, glam_args)
                    __unvisited_alt_433_stored_466 = glam_dimension_size(_unvisited_alt_433, 0)
                    _frontier_stored_467 = glam_dimension_size(frontier, 0)
                    _push_pull_cost_470 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
                    _push_pull_cost_471 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
                    _push_pull_condition_472 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _push_pull_condition_472, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_d34da69be69249208f5ad9d5b98bdb37(_G_T_445, __unvisited_alt_433_stored_466, _frontier_stored_467, __G_T_465_stored_468, G, _G_stored_447, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, frontier, level, level_idx, unvisited, _push_pull_cost_470, _push_pull_cost_471, _push_pull_condition_472)
                    __unvisited_alt_433_stored_466 = glam_release!(__unvisited_alt_433_stored_466, glam_args)
                    _frontier_stored_467 = glam_release!(_frontier_stored_467, glam_args)
                    _push_pull_cost_470 = glam_release!(_push_pull_cost_470, glam_args)
                    _push_pull_cost_471 = glam_release!(_push_pull_cost_471, glam_args)
                    if _push_pull_condition_472[]
                        _push_pull_condition_472 = glam_release!(_push_pull_condition_472, glam_args)
                        _frontier_420 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_445, 0), ))
                        _short_circuit_1681 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_420, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_f237ff94d4c84fa1a8a913b9abba2dd0(frontier, _G_T_445, _unvisited_alt_433, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_in_dense_435, G, level, level_idx, unvisited, _frontier_420, _short_circuit_1681, finch_size(frontier, 0), finch_size(_G_T_445, 0))
                        _short_circuit_1681 = glam_release!(_short_circuit_1681, glam_args)
                    else
                        _push_pull_condition_472 = glam_release!(_push_pull_condition_472, glam_args)
                        _frontier_420 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_420, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_e934fe958f5549d19131964862adbab0(frontier, G, _unvisited_alt_433, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_in_dense_435, level, level_idx, unvisited, _frontier_420, finch_size(frontier, 0), finch_size(G, 1))
                    end
                end
            end
            if _frontier_in_dense_428[]
                _frontier_in_dense_428 = glam_release!(_frontier_in_dense_428, glam_args)
                _frontier_alt_426 = glam_release!(_frontier_alt_426, glam_args)
                _frontier_alt_426 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_420, 0), ))
                _frontier_nnz_431 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _frontier_use_dense_429 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_430 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_to_sparse_430, _frontier_use_dense_429, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_752209edb70c4103a2115e5604206262(_frontier_420, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, _frontier_alt_426, _frontier_nnz_431, _frontier_use_dense_429, _frontier_to_sparse_430, finch_size(_frontier_420, 0), finch_size(_frontier_alt_426, 0))
                _frontier_420 = glam_release!(_frontier_420, glam_args)
                _frontier_nnz_431 = glam_release!(_frontier_nnz_431, glam_args)
                if _frontier_to_sparse_430[]
                    _frontier_to_sparse_430 = glam_release!(_frontier_to_sparse_430, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_426, 0), ))
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_use_dense_429, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_ed28ee2cc7664151a98827f833df1c03(_frontier_alt_426, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_use_dense_429, _unvisited_alt_433, _unvisited_in_dense_435, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_426, 0))
                else
                    _frontier_to_sparse_430 = glam_release!(_frontier_to_sparse_430, glam_args)
                end
            else
                _frontier_in_dense_428 = glam_release!(_frontier_in_dense_428, glam_args)
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_420, 0), ))
                (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_420, _frontier_alt_426, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_49647b6324f64963986a1400426d8ecd(_frontier_420, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _unvisited_alt_433, _unvisited_in_dense_435, G, level, level_idx, unvisited, frontier, finch_size(_frontier_420, 0))
                _frontier_stored_432 = glam_dimension_size(frontier, 0)
                _frontier_use_dense_429 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_420, _frontier_alt_426, _frontier_use_dense_429, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_7428c42c1b8b42ff9238205618f0366b(_frontier_stored_432, frontier, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_420, _frontier_alt_426, _unvisited_alt_433, _unvisited_in_dense_435, G, level, level_idx, unvisited, _frontier_use_dense_429)
                _frontier_stored_432 = glam_release!(_frontier_stored_432, glam_args)
                if _frontier_use_dense_429[]
                    _frontier_alt_426 = glam_release!(_frontier_alt_426, glam_args)
                    _frontier_alt_426 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_420, 0), ))
                    (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_use_dense_429, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_c3553e5e1bd34c5c9d801ad583f26bb9(_frontier_420, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_use_dense_429, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, _frontier_alt_426, finch_size(_frontier_420, 0))
                    _frontier_420 = glam_release!(_frontier_420, glam_args)
                else
                    _frontier_420 = glam_release!(_frontier_420, glam_args)
                end
            end
            _frontier_in_dense_428 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _frontier_use_dense_429, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, ) = kernel_1fe1aa711e5448a5b601ff3c5dcd3d56(_frontier_use_dense_429, level_idx, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, unvisited, _frontier_in_dense_428)
            if _frontier_use_dense_429[]
                _frontier_use_dense_429 = glam_release!(_frontier_use_dense_429, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_b735b29b32a6472c9e2a72b46e37b330(_frontier_alt_426, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, unvisited, nonempty, finch_size(_frontier_alt_426, 0))
            else
                _frontier_use_dense_429 = glam_release!(_frontier_use_dense_429, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_00f57e0c2cdb4833a9c1435d75ceca83(frontier, __G_T_445_stored_446, __G_T_451_stored_453, __G_T_458_stored_460, __G_T_465_stored_468, _G_T_445, _G_stored_447, _frontier_alt_426, _frontier_in_dense_428, _unvisited_alt_433, _unvisited_in_dense_435, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    _frontier_alt_426 = glam_release!(_frontier_alt_426, glam_args)
    _unvisited_alt_433 = glam_release!(_unvisited_alt_433, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_428[]
        _frontier_in_dense_428 = glam_release!(_frontier_in_dense_428, glam_args)
    else
        _frontier_in_dense_428 = glam_release!(_frontier_in_dense_428, glam_args)
    end
    _unvisited_in_alt_444 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_unvisited_in_alt_444, level, ) = kernel_34a51e08e3204e84abf375774fdfec3d(_unvisited_in_dense_435, level, _unvisited_in_alt_444)
    _unvisited_in_dense_435 = glam_release!(_unvisited_in_dense_435, glam_args)
    if _unvisited_in_alt_444[]
        _unvisited_in_alt_444 = glam_release!(_unvisited_in_alt_444, glam_args)
    else
        _unvisited_in_alt_444 = glam_release!(_unvisited_in_alt_444, glam_args)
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
