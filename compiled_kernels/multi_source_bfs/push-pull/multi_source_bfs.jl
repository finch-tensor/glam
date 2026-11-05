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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#8887 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8888 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8887, #init_arg#8888, G, S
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#8889 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8890 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8889, #init_arg#8890, G, S, level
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8891 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8892 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8891, #init_arg#8892, G, frontier, level, level_idx, nonempty, unvisited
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#8895 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8896 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#8884, #init_arg#8895, #init_arg#8896, G, frontier, level, level_idx, nonempty, unvisited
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8903 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8904 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #init_arg#8903, #init_arg#8904, G, frontier, level, level_idx, nonempty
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
# arguments: #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8916 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8917 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#8894, #frontier_in_dense#8897, #init_arg#8916, #init_arg#8917, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, nonempty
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
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, nonempty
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
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, nonempty, unvisited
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
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_0d535dabfd9e4e29b153d4b2604b4c33(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v24,v25)
        for v40 = 1:v24
            for v41 = 1:v25
                v0[v41,v40] |= (v1[v41,v40] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v20,v0,v2,v21
    end
end)

# block kernel 9
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz#8908 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#8906 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#8907 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_to_sparse#8907, #unvisited_use_dense#8906, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_71529c876b1e4fdcb8338bcfa6479c4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v40,v41)
        v20 .= false
        for v42 = 1:v24
            for v43 = 1:v25
                v20[v43,v42] <<Finch.initwrite(false)>>= isequal(v0[v43,v42],0)
            end
        end
        v21 .= 0
        for v44 = 1:v40
            for v45 = 1:v41
                v21[] += !isequal(v20[v45,v44],false)
            end
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > (0.01 * (finch_size(v20,0) * finch_size(v20,1))))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v22,v17,v18,v0,v19,v20
    end
end)

# block kernel 10
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#8906 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_use_dense#8906, G, frontier, level, level_idx, unvisited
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_994806d4b68347d8aef2457422a24323(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                if !isequal(v0[v41,v40],false)
                    v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v16,v17,v18,v19,v20,v0
    end
end)

# block kernel 11
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_667e82d26da2452ea6fa1528bac09d23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(isequal(v0[v40,v39],0),false)
                    v20[v40,v39] <<Finch.initwrite(false)>>= isequal(v0[v40,v39],0)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v20,v16,v17,v0,v18,v19
    end
end)

# block kernel 12
# arguments: #unvisited_stored#8909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_use_dense#8906 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_use_dense#8906, G, frontier, level, level_idx, unvisited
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
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7eb6a089c3d1410a825ed60ec9f9f1d8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v22,v17,v18,v19,v20,v21
    end
end)

# block kernel 13
# arguments: #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#8906 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_use_dense#8906, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_2d1137e89cc9488e8ffed3d7a3628ed0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 14
# arguments: #unvisited_use_dense#8906 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, #unvisited_use_dense#8906, G, frontier, level, level_idx, unvisited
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d37779401b754eb895c3418faadd728c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22,v0,v17,v18,v19,v20,v21
    end
end)

# block kernel 15
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#8938 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8939 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8940 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #push_pull_condition#8940, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4a1e62ed7e4d47888d0881ef3f5123a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(finch_size(v0,1),v3[]),1))
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v4,0)),1)) * max(min(v5[],finch_size(v1,1)),1))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v20[] <= v21[])
        return v3,v6,v7,v8,v9,v10,v11,v12,v2,v5,v13,v0,v14,v22,v15,v16,v4,v17,v18,v19,v1
    end
end)

# block kernel 16
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#9940 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_2253c7c05f764334b167a8a8451b437a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if !isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[v42,v40],v1[v42,v41]),v2[v41,v40])
                    end
                    v20[v41,v40] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v2
    end
end)

# block kernel 17
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_c31c7f6d34c44ccc8cd7860e72196ad5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[v41,v39])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v0,v14,v15,v16,v1,v17,v18,v19,v2
    end
end)

# block kernel 18
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_nnz#8921 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8884_use_dense#8919 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8884_to_sparse#8920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_to_sparse#8920, ##frontier#8884_use_dense#8919, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_94e656c488374f09968b09802e998a98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= 0
        for v42 = 1:v24
            for v43 = 1:v25
                v21[] += !isequal(v0[v43,v42],false)
            end
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > (0.01 * (finch_size(v0,0) * finch_size(v0,1))))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v23,v22,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 19
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_use_dense#8919 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8919, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_306dfa46994b450baf391a77299a41aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

# block kernel 20
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#8944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8946 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier_alt#8894, #frontier_in_dense#8897, #push_pull_condition#8946, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0a1feb0f7060401487f8488c0ab445cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(finch_size(v0,1),v3[]),1))
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v4,0)),1)) * max(min(v5[],finch_size(v1,1)),1))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v20[] <= v21[])
        return v6,v3,v7,v8,v9,v10,v11,v12,v13,v2,v5,v0,v14,v22,v15,v16,v4,v17,v18,v19,v1
    end
end)

# block kernel 21
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10201 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_f6aa066808a64384a5c2fd9f0dc9cb02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if !isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[v42,v40],v1[v42,v41]),v2[v41,v40])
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

# block kernel 22
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_975c3b75896744f3b2b0afc4b0b88ac5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        if !isequal(Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[v41,v39]),false)
                            v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[v41,v39])
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v0,v14,v15,v16,v1,v17,v18,v19,v2
    end
end)

# block kernel 23
# arguments: ##frontier#8884_stored#8922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_use_dense#8919 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8919, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2e6e2c4787054fa993d5e2f6f3e8681e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v22,v11,v12,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 24
# arguments: #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_use_dense#8919 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8919, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_7da7ba607a354deb85763f2b26d579e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 25
# arguments: ##frontier#8884_use_dense#8919 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f8ab81abeae745f5b8c966b1544f2f43(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v22,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 26
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#8902_stored#8948 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#8951 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8953 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #push_pull_condition#8953, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8bbe6b2fad7b43788d4e14094ad18e8c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)) * max(min(finch_size(v0,1),v4[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v5,0)),1)) * max(min(v6[],v3[]),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v7,v8,v4,v9,v10,v11,v12,v13,v2,v6,v14,v0,v15,v23,v1,v16,v5,v17,v18,v19,v20
    end
end)

# block kernel 27
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10586 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_627bcfe8b2674d9eb2b33b41e8de15df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if !isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[v42,v40],v1[v42,v41]),v2[v41,v40])
                    end
                    v20[v41,v40] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v0,v13,v2,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 28
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_f3aaed6dd1904c07b98893dc7fc90240(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[Finch.follow(v41),v39])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v0,v14,v2,v15,v1,v16,v17,v18,v19
    end
end)

# block kernel 29
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_nnz#8925 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8884_use_dense#8923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8884_to_sparse#8924 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_to_sparse#8924, ##frontier#8884_use_dense#8923, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_94e656c488374f09968b09802e998a98

# block kernel 30
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_use_dense#8923 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8923, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_306dfa46994b450baf391a77299a41aa

# block kernel 31
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#8902_stored#8955 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#8958 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier_alt#8894, #frontier_in_dense#8897, #push_pull_condition#8960, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ca4257da34ba48f9bb184bdcbc71ddc0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)) * max(min(finch_size(v0,1),v4[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v5,0)),1)) * max(min(v6[],v3[]),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v7,v8,v9,v4,v10,v11,v12,v13,v14,v2,v6,v0,v15,v23,v1,v16,v5,v17,v18,v19,v20
    end
end)

# block kernel 32
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10911 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_2e623a79c3ba45e99a7e6786103ca110(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if !isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[v42,v40],v1[v42,v41]),v2[v41,v40])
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

# block kernel 33
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_38e9c94cbc2f454e9ac51606cc90c8b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        if !isequal(Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[Finch.follow(v41),v39]),false)
                            v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[Finch.follow(v41),v39])
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v0,v14,v2,v15,v1,v16,v17,v18,v19
    end
end)

# block kernel 34
# arguments: ##frontier#8884_stored#8926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_use_dense#8923 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8923, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_2e6e2c4787054fa993d5e2f6f3e8681e

# block kernel 35
# arguments: #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_use_dense#8923 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8923, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_7da7ba607a354deb85763f2b26d579e2

# block kernel 36
# arguments: ##frontier#8884_use_dense#8923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_f8ab81abeae745f5b8c966b1544f2f43

# block kernel 37
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_149b95e19a814a2ca664472ed0280cdf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v24,v25)
        for v40 = 1:v24
            for v41 = 1:v25
                v0[v41,v40] |= (v1[v41,v40] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v1,v0,v2,v21
    end
end)

# block kernel 38
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz#8912 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#8910 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#8911 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_to_sparse#8911, #unvisited_use_dense#8910, G, frontier, level, level_idx, unvisited
# reuses kernel_71529c876b1e4fdcb8338bcfa6479c4d

# block kernel 39
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#8910 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_use_dense#8910, G, frontier, level, level_idx, unvisited
# reuses kernel_994806d4b68347d8aef2457422a24323

# block kernel 40
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, G, frontier, level, level_idx, unvisited
# reuses kernel_667e82d26da2452ea6fa1528bac09d23

# block kernel 41
# arguments: #unvisited_stored#8913 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_use_dense#8910 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_use_dense#8910, G, frontier, level, level_idx, unvisited
# reuses kernel_7eb6a089c3d1410a825ed60ec9f9f1d8

# block kernel 42
# arguments: #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_use_dense#8910 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_use_dense#8910, G, frontier, level, level_idx, unvisited
# reuses kernel_2d1137e89cc9488e8ffed3d7a3628ed0

# block kernel 43
# arguments: #unvisited_use_dense#8910 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, #unvisited_use_dense#8910, G, frontier, level, level_idx, unvisited
# reuses kernel_d37779401b754eb895c3418faadd728c

# block kernel 44
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#8965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8967 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #push_pull_condition#8967, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4e5564db90cf4640985dfae799a2fb44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(v3[],v4[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v3[],finch_size(v5,0)),1)) * max(min(v6[],finch_size(v1,1)),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v7,v8,v9,v10,v4,v11,v12,v13,v2,v6,v14,v15,v16,v23,v17,v18,v5,v0,v19,v20,v1
    end
end)

# block kernel 45
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#11684 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_de2cdf6cbb7647a08eaaf18b603e8729(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if !isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[Finch.follow(v42),v40],v1[v42,v41]),v2[v41,v40])
                    end
                    v20[v41,v40] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v13,v14,v15,v16,v17,v0,v18,v19,v2
    end
end)

# block kernel 46
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_fbccfbda6e7c40e69a4c40ba264f65cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[v41,v39])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v14,v15,v16,v17,v1,v0,v18,v19,v2
    end
end)

# block kernel 47
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_nnz#8929 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8884_use_dense#8927 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8884_to_sparse#8928 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_to_sparse#8928, ##frontier#8884_use_dense#8927, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_94e656c488374f09968b09802e998a98

# block kernel 48
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_use_dense#8927 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8927, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_306dfa46994b450baf391a77299a41aa

# block kernel 49
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#8972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8974 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier_alt#8894, #frontier_in_dense#8897, #push_pull_condition#8974, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bfa0bc0a07604302be32f9aad4188035(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(v3[],v4[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v3[],finch_size(v5,0)),1)) * max(min(v6[],finch_size(v1,1)),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v7,v8,v9,v10,v11,v4,v12,v13,v14,v2,v6,v15,v16,v23,v17,v18,v5,v0,v19,v20,v1
    end
end)

# block kernel 50
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#12009 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_4c9c3726626d43a18b3efa4308ff404d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if !isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[Finch.follow(v42),v40],v1[v42,v41]),v2[v41,v40])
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

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_43efd83142dd4d849d218c90e5d3c9c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        if !isequal(Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[v41,v39]),false)
                            v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[v41,v39])
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v14,v15,v16,v17,v1,v0,v18,v19,v2
    end
end)

# block kernel 52
# arguments: ##frontier#8884_stored#8930 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_use_dense#8927 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8927, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_2e6e2c4787054fa993d5e2f6f3e8681e

# block kernel 53
# arguments: #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_use_dense#8927 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8927, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_7da7ba607a354deb85763f2b26d579e2

# block kernel 54
# arguments: ##frontier#8884_use_dense#8927 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_f8ab81abeae745f5b8c966b1544f2f43

# block kernel 55
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#8902_stored#8976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#8977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#8980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8981 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8982 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #push_pull_condition#8982, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_18db3080e9994802b84d0a270ca5a1a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)) * max(min(v4[],v5[]),1))
        v23 .= 0.0
        v23[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v4[],finch_size(v6,0)),1)) * max(min(v7[],v3[]),1))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v22[] <= v23[])
        return v8,v9,v10,v11,v12,v13,v5,v14,v2,v7,v15,v16,v17,v24,v1,v18,v6,v0,v19,v20,v21
    end
end)

# block kernel 56
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #short_circuit#12396 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_30e5d4ef2544486ea109b44c59f7986f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if !isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[Finch.follow(v42),v40],v1[v42,v41]),v2[v41,v40])
                    end
                    v20[v41,v40] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v13,v14,v2,v15,v16,v0,v17,v18,v19
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_e6036544305c43eeb1f1d27773c5cf11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[Finch.follow(v41),v39])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v14,v15,v2,v16,v1,v0,v17,v18,v19
    end
end)

# block kernel 58
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_nnz#8933 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8884_use_dense#8931 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8884_to_sparse#8932 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_to_sparse#8932, ##frontier#8884_use_dense#8931, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_94e656c488374f09968b09802e998a98

# block kernel 59
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_use_dense#8931 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8931, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_306dfa46994b450baf391a77299a41aa

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#8902_stored#8984 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#8985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#8988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#8989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#8990 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier_alt#8894, #frontier_in_dense#8897, #push_pull_condition#8990, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0252d7f1b70b424c8cdaafb105d92152(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)) * max(min(v4[],v5[]),1))
        v23 .= 0.0
        v23[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v4[],finch_size(v6,0)),1)) * max(min(v7[],v3[]),1))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v22[] <= v23[])
        return v8,v9,v10,v11,v12,v13,v14,v5,v15,v2,v7,v16,v17,v24,v1,v18,v6,v0,v19,v20,v21
    end
end)

# block kernel 61
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#12723 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_f5228536dc8243e0922ae5b4f54ff129(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v40 = 1:v22
            for v41 = 1:v24
                if !isequal(v2[v41,v40],false)
                    v21 .= false
                    for v42 = 1:v23
                        v21[] |= Finch.and(Finch.and(v0[Finch.follow(v42),v40],v1[v42,v41]),v2[v41,v40])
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

# block kernel 62
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_58e09035d54b45f2a043f078544a13a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(v0[v40,v39],false)
                    for v41 = 1:v24
                        if !isequal(Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[Finch.follow(v41),v39]),false)
                            v20[v41,v39] |= Finch.and(Finch.and(v0[v40,v39],v1[v41,v40]),v2[Finch.follow(v41),v39])
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v14,v15,v2,v16,v1,v0,v17,v18,v19
    end
end)

# block kernel 63
# arguments: ##frontier#8884_stored#8934 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_use_dense#8931 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8931, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_2e6e2c4787054fa993d5e2f6f3e8681e

# block kernel 64
# arguments: #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_use_dense#8931 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_use_dense#8931, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_7da7ba607a354deb85763f2b26d579e2

# block kernel 65
# arguments: ##frontier#8884_use_dense#8931 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_f8ab81abeae745f5b8c966b1544f2f43

# block kernel 66
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#8900 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#8898 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8899 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_to_sparse#8899, #frontier_use_dense#8898, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_0fa8fe3adbeb4f4d9a035fb215604e63(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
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
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > (0.01 * (finch_size(v20,0) * finch_size(v20,1))))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v20,v23,v22,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 67
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8898 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_use_dense#8898, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_a4831d6d66d84234aae7bfb8d93ceac6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

# block kernel 68
# arguments: ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_bcb4044398d442fd99cab14bbb0c738c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

# block kernel 69
# arguments: #frontier_stored#8901 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8898 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_use_dense#8898, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e77b2c55aa614c9a813575f31ea68cdf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v16,v17,v18,v1,v19,v20,v21
    end
end)

# block kernel 70
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8898 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_use_dense#8898, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_85366f9266af4e729331f5fd7113bec0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21,v14,v15,v16,v17,v0,v18,v19,v20
    end
end)

# block kernel 71
# arguments: #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#8900 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#8898 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8899 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_to_sparse#8899, #frontier_use_dense#8898, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_b2b7b34230f045848e77b8cbbc5e7c0f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v40,v41)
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
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > (0.01 * (finch_size(v20,0) * finch_size(v20,1))))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v20,v23,v22,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 72
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8898 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_use_dense#8898, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_7064ce9388f0435ea5195483f611f48d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

# block kernel 73
# arguments: #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_3723fb7e23974c2e957971c1a593fc8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

# block kernel 74
# arguments: #frontier_stored#8901 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8898 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_use_dense#8898, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
# reuses kernel_e77b2c55aa614c9a813575f31ea68cdf

# block kernel 75
# arguments: #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8898 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_use_dense#8898, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_1957153675eb49d9ad6579b4afe6b297(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                v21[v41,v40] <<Finch.initwrite(false)>>= v0[v41,v40]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 76
# arguments: #frontier_use_dense#8898 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #frontier_use_dense#8898, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, unvisited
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e318cbec17684678ab2cd86a69b3ce21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v0,v16,v17,v18,v19,v20,v1,v21
    end
end)

# block kernel 77
# arguments: #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, nonempty, unvisited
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_2a74b5a7fbd44ca1b4539951f4e000c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v41 = 1:v23
            for v42 = 1:v24
                v22[] |= v0[v42,v41]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20,v22,v21
    end
end)

# block kernel 78
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#8935_stored#8936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8941_stored#8942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8947_stored#8949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8954_stored#8956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8961_stored#8963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8968_stored#8970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8975_stored#8978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8983_stored#8986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8884_alt#8915 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#8935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8884 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8897 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#8902 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8935_stored#8936, ##G_T#8941_stored#8942, ##G_T#8947_stored#8949, ##G_T#8954_stored#8956, ##G_T#8961_stored#8963, ##G_T#8968_stored#8970, ##G_T#8975_stored#8978, ##G_T#8983_stored#8986, ##frontier#8884_alt#8915, ##frontier#8884_in_dense#8918, #G_T#8935, #G_stored#8937, #frontier#8884, #frontier_alt#8894, #frontier_in_dense#8897, #unvisited_alt#8902, #unvisited_in_dense#8905, G, frontier, level, level_idx, nonempty, unvisited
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_0dc1024688b344d2a826cb8704a9a94b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v41 = 1:v23
            for v42 = 1:v24
                v22[] |= v0[v42,v41]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v0,v19,v20,v22,v21
    end
end)

# block kernel 79
# arguments: #unvisited_in_dense#8905 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8884_in_dense#8918 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #unvisited_in_alt#8914 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8884_in_dense#8918, #unvisited_in_alt#8914, level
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
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))

function multi_source_bfs(G, S)
    local _init_arg_8887, _init_arg_8888, level, _init_arg_8889, _init_arg_8890, unvisited, frontier, level_idx, nonempty, _init_arg_8891, _init_arg_8892, _frontier_8884, _init_arg_8895, _init_arg_8896, _frontier_alt_8894, _frontier_in_dense_8897, _init_arg_8903, _init_arg_8904, _unvisited_alt_8902, _unvisited_in_dense_8905, _init_arg_8916, _init_arg_8917, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _unvisited_nnz_8908, _unvisited_use_dense_8906, _unvisited_to_sparse_8907, _unvisited_stored_8909, _push_pull_cost_8938, _push_pull_cost_8939, _push_pull_condition_8940, _short_circuit_9940, __frontier_8884_nnz_8921, __frontier_8884_use_dense_8919, __frontier_8884_to_sparse_8920, _push_pull_cost_8944, _push_pull_cost_8945, _push_pull_condition_8946, _short_circuit_10201, __frontier_8884_stored_8922, __unvisited_alt_8902_stored_8948, _push_pull_cost_8951, _push_pull_cost_8952, _push_pull_condition_8953, _short_circuit_10586, __frontier_8884_nnz_8925, __frontier_8884_use_dense_8923, __frontier_8884_to_sparse_8924, __unvisited_alt_8902_stored_8955, _push_pull_cost_8958, _push_pull_cost_8959, _push_pull_condition_8960, _short_circuit_10911, __frontier_8884_stored_8926, _unvisited_nnz_8912, _unvisited_use_dense_8910, _unvisited_to_sparse_8911, _unvisited_stored_8913, _frontier_stored_8962, _push_pull_cost_8965, _push_pull_cost_8966, _push_pull_condition_8967, _short_circuit_11684, __frontier_8884_nnz_8929, __frontier_8884_use_dense_8927, __frontier_8884_to_sparse_8928, _frontier_stored_8969, _push_pull_cost_8972, _push_pull_cost_8973, _push_pull_condition_8974, _short_circuit_12009, __frontier_8884_stored_8930, __unvisited_alt_8902_stored_8976, _frontier_stored_8977, _push_pull_cost_8980, _push_pull_cost_8981, _push_pull_condition_8982, _short_circuit_12396, __frontier_8884_nnz_8933, __frontier_8884_use_dense_8931, __frontier_8884_to_sparse_8932, __unvisited_alt_8902_stored_8984, _frontier_stored_8985, _push_pull_cost_8988, _push_pull_cost_8989, _push_pull_condition_8990, _short_circuit_12723, __frontier_8884_stored_8934, _frontier_nnz_8900, _frontier_use_dense_8898, _frontier_to_sparse_8899, _frontier_stored_8901, _unvisited_in_alt_8914
    glam_args = (G, S, )
    _init_arg_8887 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8888 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8887, _init_arg_8888, G, S, ) = kernel_0c817eaedc514a3db732d551421e3226(S, G, _init_arg_8887, _init_arg_8888)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_8887[]) * Int(_init_arg_8888[]))), Int(_init_arg_8888[])), Int(_init_arg_8887[])))
    _init_arg_8887 = glam_release!(_init_arg_8887, glam_args)
    _init_arg_8888 = glam_release!(_init_arg_8888, glam_args)
    _init_arg_8889 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8890 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8889, _init_arg_8890, G, S, level, ) = kernel_36843bad26144a0cad3a074f4b68c70d(S, G, level, _init_arg_8889, _init_arg_8890)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8889[]) * Int(_init_arg_8890[]))), Int(_init_arg_8890[])), Int(_init_arg_8889[])))
    _init_arg_8889 = glam_release!(_init_arg_8889, glam_args)
    _init_arg_8890 = glam_release!(_init_arg_8890, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8891 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8892 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8891, _init_arg_8892, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_eeaad7a6624949668a9ca7e1172e8cb7(S, G, level, unvisited, frontier, level_idx, nonempty, _init_arg_8891, _init_arg_8892, finch_size(S, 0), finch_size(S, 1), finch_size(frontier, 0), finch_size(frontier, 1))
    _frontier_8884 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8891[]) * Int(_init_arg_8892[]))), Int(_init_arg_8892[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8891[]) + 1)), zeros(Bool, Int(_init_arg_8891[]) * Int(_init_arg_8892[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8891[])))
    _init_arg_8891 = glam_release!(_init_arg_8891, glam_args)
    _init_arg_8892 = glam_release!(_init_arg_8892, glam_args)
    _init_arg_8895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8896 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_8884, _init_arg_8895, _init_arg_8896, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_114904b161504abb8303b66bc069d8d1(frontier, _frontier_8884, G, level, level_idx, nonempty, unvisited, _init_arg_8895, _init_arg_8896)
    _frontier_alt_8894 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8895[]) * Int(_init_arg_8896[]))), Int(_init_arg_8896[])), Int(_init_arg_8895[])))
    _init_arg_8895 = glam_release!(_init_arg_8895, glam_args)
    _init_arg_8896 = glam_release!(_init_arg_8896, glam_args)
    _frontier_in_dense_8897 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8903 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8904 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _init_arg_8903, _init_arg_8904, G, frontier, level, level_idx, nonempty, ) = kernel_40d2632bf01f4d5d91e69a0200fc266d(unvisited, _frontier_8884, _frontier_alt_8894, G, frontier, level, level_idx, nonempty, _frontier_in_dense_8897, _init_arg_8903, _init_arg_8904)
    unvisited = glam_release!(unvisited, glam_args)
    _unvisited_alt_8902 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8903[]) * Int(_init_arg_8904[]))), Int(_init_arg_8904[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8903[]) + 1)), zeros(Bool, Int(_init_arg_8903[]) * Int(_init_arg_8904[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8903[])))
    _init_arg_8903 = glam_release!(_init_arg_8903, glam_args)
    _init_arg_8904 = glam_release!(_init_arg_8904, glam_args)
    _unvisited_in_dense_8905 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8916 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8917 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_8894, _frontier_in_dense_8897, _init_arg_8916, _init_arg_8917, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, nonempty, ) = kernel_3b6785006dae451fb977890652be1a54(_frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, G, frontier, level, level_idx, nonempty, _unvisited_in_dense_8905, _init_arg_8916, _init_arg_8917)
    _frontier_8884 = glam_release!(_frontier_8884, glam_args)
    __frontier_8884_alt_8915 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8916[]) * Int(_init_arg_8917[]))), Int(_init_arg_8917[])), Int(_init_arg_8916[])))
    _init_arg_8916 = glam_release!(_init_arg_8916, glam_args)
    _init_arg_8917 = glam_release!(_init_arg_8917, glam_args)
    __frontier_8884_in_dense_8918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, nonempty, ) = kernel_c753426ce125401e80c289d6e130d5bb(__frontier_8884_alt_8915, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, nonempty, __frontier_8884_in_dense_8918)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
        _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
        nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_ac98cb38bf694a45922456505f9b10dc(level, frontier, level_idx, G, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, unvisited, _frontier_8884, nonempty, finch_size(level, 0), finch_size(level, 1), finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1))
        _G_T_8935 = glam_transpose(G, (1, 0,))
        _G_stored_8937 = glam_dimension_size(G, 1)
        __G_T_8935_stored_8936 = glam_dimension_size(_G_T_8935, 1)
        __G_T_8941_stored_8942 = glam_dimension_size(_G_T_8935, 1)
        __G_T_8947_stored_8949 = glam_dimension_size(_G_T_8935, 1)
        __G_T_8954_stored_8956 = glam_dimension_size(_G_T_8935, 1)
        __G_T_8961_stored_8963 = glam_dimension_size(_G_T_8935, 1)
        __G_T_8968_stored_8970 = glam_dimension_size(_G_T_8935, 1)
        __G_T_8975_stored_8978 = glam_dimension_size(_G_T_8935, 1)
        __G_T_8983_stored_8986 = glam_dimension_size(_G_T_8935, 1)
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_8897[]
                (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_0d535dabfd9e4e29b153d4b2604b4c33(level, _frontier_alt_8894, level_idx, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, unvisited, finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1))
                if _unvisited_in_dense_8905[]
                    _unvisited_in_dense_8905 = glam_release!(_unvisited_in_dense_8905, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
                    _unvisited_nnz_8908 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_8906 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_8907 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_to_sparse_8907, _unvisited_use_dense_8906, G, frontier, level, level_idx, unvisited, ) = kernel_71529c876b1e4fdcb8338bcfa6479c4d(level, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, G, frontier, level_idx, unvisited, _unvisited_nnz_8908, _unvisited_use_dense_8906, _unvisited_to_sparse_8907, finch_size(level, 0), finch_size(level, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
                    _unvisited_nnz_8908 = glam_release!(_unvisited_nnz_8908, glam_args)
                    if _unvisited_to_sparse_8907[]
                        _unvisited_to_sparse_8907 = glam_release!(_unvisited_to_sparse_8907, glam_args)
                        _unvisited_alt_8902 = glam_release!(_unvisited_alt_8902, glam_args)
                        _unvisited_alt_8902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_use_dense_8906, G, frontier, level, level_idx, unvisited, ) = kernel_994806d4b68347d8aef2457422a24323(unvisited, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_use_dense_8906, G, frontier, level, level_idx, _unvisited_alt_8902, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_8907 = glam_release!(_unvisited_to_sparse_8907, glam_args)
                    end
                else
                    _unvisited_in_dense_8905 = glam_release!(_unvisited_in_dense_8905, glam_args)
                    _unvisited_alt_8902 = glam_release!(_unvisited_alt_8902, glam_args)
                    _unvisited_alt_8902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, G, frontier, level, level_idx, unvisited, ) = kernel_667e82d26da2452ea6fa1528bac09d23(level, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, G, frontier, level_idx, unvisited, _unvisited_alt_8902, finch_size(level, 0), finch_size(level, 1))
                    _unvisited_stored_8909 = glam_dimension_size(_unvisited_alt_8902, 1)
                    _unvisited_use_dense_8906 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_use_dense_8906, G, frontier, level, level_idx, unvisited, ) = kernel_7eb6a089c3d1410a825ed60ec9f9f1d8(_unvisited_stored_8909, _unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_8906)
                    _unvisited_stored_8909 = glam_release!(_unvisited_stored_8909, glam_args)
                    if _unvisited_use_dense_8906[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_unvisited_alt_8902, 0), finch_size(_unvisited_alt_8902, 1), ))
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_use_dense_8906, G, frontier, level, level_idx, unvisited, ) = kernel_2d1137e89cc9488e8ffed3d7a3628ed0(_unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_use_dense_8906, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_8902, 0), finch_size(_unvisited_alt_8902, 1))
                    end
                end
                _unvisited_in_dense_8905 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, _unvisited_use_dense_8906, G, frontier, level, level_idx, unvisited, ) = kernel_d37779401b754eb895c3418faadd728c(_unvisited_use_dense_8906, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_8905)
                if _unvisited_use_dense_8906[]
                    _unvisited_use_dense_8906 = glam_release!(_unvisited_use_dense_8906, glam_args)
                    if __frontier_8884_in_dense_8918[]
                        __frontier_8884_in_dense_8918 = glam_release!(__frontier_8884_in_dense_8918, glam_args)
                        _push_pull_cost_8938 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8939 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8940 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _push_pull_condition_8940, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_4a1e62ed7e4d47888d0881ef3f5123a1(_frontier_alt_8894, unvisited, _G_T_8935, __G_T_8935_stored_8936, G, _G_stored_8937, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _frontier_8884, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, frontier, level, level_idx, _push_pull_cost_8938, _push_pull_cost_8939, _push_pull_condition_8940)
                        __frontier_8884_alt_8915 = glam_release!(__frontier_8884_alt_8915, glam_args)
                        _push_pull_cost_8938 = glam_release!(_push_pull_cost_8938, glam_args)
                        _push_pull_cost_8939 = glam_release!(_push_pull_cost_8939, glam_args)
                        if _push_pull_condition_8940[]
                            _push_pull_condition_8940 = glam_release!(_push_pull_condition_8940, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8894, 0), finch_size(_G_T_8935, 0), ))
                            _short_circuit_9940 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_2253c7c05f764334b167a8a8451b437a(_frontier_alt_8894, _G_T_8935, unvisited, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_stored_8937, _frontier_8884, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, __frontier_8884_alt_8915, _short_circuit_9940, finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1), finch_size(_G_T_8935, 0))
                            _short_circuit_9940 = glam_release!(_short_circuit_9940, glam_args)
                        else
                            _push_pull_condition_8940 = glam_release!(_push_pull_condition_8940, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8894, 0), finch_size(G, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_c31c7f6d34c44ccc8cd7860e72196ad5(_frontier_alt_8894, G, unvisited, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, frontier, level, level_idx, __frontier_8884_alt_8915, finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1), finch_size(G, 1))
                        end
                        __frontier_8884_nnz_8921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8884_use_dense_8919 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8884_to_sparse_8920 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_to_sparse_8920, __frontier_8884_use_dense_8919, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_94e656c488374f09968b09802e998a98(__frontier_8884_alt_8915, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_nnz_8921, __frontier_8884_use_dense_8919, __frontier_8884_to_sparse_8920, finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1))
                        __frontier_8884_nnz_8921 = glam_release!(__frontier_8884_nnz_8921, glam_args)
                        if __frontier_8884_to_sparse_8920[]
                            __frontier_8884_to_sparse_8920 = glam_release!(__frontier_8884_to_sparse_8920, glam_args)
                            _frontier_8884 = glam_release!(_frontier_8884, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8919, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_306dfa46994b450baf391a77299a41aa(__frontier_8884_alt_8915, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_use_dense_8919, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, _frontier_8884, finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1))
                        else
                            __frontier_8884_to_sparse_8920 = glam_release!(__frontier_8884_to_sparse_8920, glam_args)
                        end
                    else
                        __frontier_8884_in_dense_8918 = glam_release!(__frontier_8884_in_dense_8918, glam_args)
                        _push_pull_cost_8944 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8945 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8946 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _push_pull_condition_8946, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_0a1feb0f7060401487f8488c0ab445cd(_frontier_alt_8894, unvisited, _G_T_8935, __G_T_8941_stored_8942, G, _G_stored_8937, __G_T_8935_stored_8936, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, frontier, level, level_idx, _push_pull_cost_8944, _push_pull_cost_8945, _push_pull_condition_8946)
                        _frontier_8884 = glam_release!(_frontier_8884, glam_args)
                        _push_pull_cost_8944 = glam_release!(_push_pull_cost_8944, glam_args)
                        _push_pull_cost_8945 = glam_release!(_push_pull_cost_8945, glam_args)
                        if _push_pull_condition_8946[]
                            _push_pull_condition_8946 = glam_release!(_push_pull_condition_8946, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8894, 0), finch_size(_G_T_8935, 0), ))
                            _short_circuit_10201 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_f6aa066808a64384a5c2fd9f0dc9cb02(_frontier_alt_8894, _G_T_8935, unvisited, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_stored_8937, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, _frontier_8884, _short_circuit_10201, finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1), finch_size(_G_T_8935, 0))
                            _short_circuit_10201 = glam_release!(_short_circuit_10201, glam_args)
                        else
                            _push_pull_condition_8946 = glam_release!(_push_pull_condition_8946, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8894, 0), finch_size(G, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_975c3b75896744f3b2b0afc4b0b88ac5(_frontier_alt_8894, G, unvisited, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, frontier, level, level_idx, _frontier_8884, finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1), finch_size(G, 1))
                        end
                        __frontier_8884_stored_8922 = glam_dimension_size(_frontier_8884, 1)
                        __frontier_8884_use_dense_8919 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8919, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_2e6e2c4787054fa993d5e2f6f3e8681e(__frontier_8884_stored_8922, _frontier_8884, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_use_dense_8919)
                        __frontier_8884_stored_8922 = glam_release!(__frontier_8884_stored_8922, glam_args)
                        if __frontier_8884_use_dense_8919[]
                            __frontier_8884_alt_8915 = glam_release!(__frontier_8884_alt_8915, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8919, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_7da7ba607a354deb85763f2b26d579e2(_frontier_8884, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_use_dense_8919, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_alt_8915, finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1))
                        end
                    end
                    __frontier_8884_in_dense_8918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_f8ab81abeae745f5b8c966b1544f2f43(__frontier_8884_use_dense_8919, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_in_dense_8918)
                    __frontier_8884_use_dense_8919 = glam_release!(__frontier_8884_use_dense_8919, glam_args)
                else
                    _unvisited_use_dense_8906 = glam_release!(_unvisited_use_dense_8906, glam_args)
                    if __frontier_8884_in_dense_8918[]
                        __frontier_8884_in_dense_8918 = glam_release!(__frontier_8884_in_dense_8918, glam_args)
                        __unvisited_alt_8902_stored_8948 = glam_dimension_size(_unvisited_alt_8902, 1)
                        __frontier_8884_alt_8915 = glam_release!(__frontier_8884_alt_8915, glam_args)
                        _push_pull_cost_8951 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8952 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8953 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _push_pull_condition_8953, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_8bbe6b2fad7b43788d4e14094ad18e8c(_frontier_alt_8894, _unvisited_alt_8902, _G_T_8935, __unvisited_alt_8902_stored_8948, __G_T_8947_stored_8949, G, _G_stored_8937, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _frontier_8884, _frontier_in_dense_8897, _unvisited_in_dense_8905, frontier, level, level_idx, unvisited, _push_pull_cost_8951, _push_pull_cost_8952, _push_pull_condition_8953)
                        __unvisited_alt_8902_stored_8948 = glam_release!(__unvisited_alt_8902_stored_8948, glam_args)
                        _push_pull_cost_8951 = glam_release!(_push_pull_cost_8951, glam_args)
                        _push_pull_cost_8952 = glam_release!(_push_pull_cost_8952, glam_args)
                        if _push_pull_condition_8953[]
                            _push_pull_condition_8953 = glam_release!(_push_pull_condition_8953, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8894, 0), finch_size(_G_T_8935, 0), ))
                            _short_circuit_10586 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_627bcfe8b2674d9eb2b33b41e8de15df(_frontier_alt_8894, _G_T_8935, _unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_stored_8937, _frontier_8884, _frontier_in_dense_8897, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_alt_8915, _short_circuit_10586, finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1), finch_size(_G_T_8935, 0))
                            _short_circuit_10586 = glam_release!(_short_circuit_10586, glam_args)
                        else
                            _push_pull_condition_8953 = glam_release!(_push_pull_condition_8953, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8894, 0), finch_size(G, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_f3aaed6dd1904c07b98893dc7fc90240(_frontier_alt_8894, G, _unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_in_dense_8897, _unvisited_in_dense_8905, frontier, level, level_idx, unvisited, __frontier_8884_alt_8915, finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1), finch_size(G, 1))
                        end
                        __frontier_8884_nnz_8925 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8884_use_dense_8923 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8884_to_sparse_8924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_to_sparse_8924, __frontier_8884_use_dense_8923, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_94e656c488374f09968b09802e998a98(__frontier_8884_alt_8915, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_nnz_8925, __frontier_8884_use_dense_8923, __frontier_8884_to_sparse_8924, finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1))
                        __frontier_8884_nnz_8925 = glam_release!(__frontier_8884_nnz_8925, glam_args)
                        if __frontier_8884_to_sparse_8924[]
                            __frontier_8884_to_sparse_8924 = glam_release!(__frontier_8884_to_sparse_8924, glam_args)
                            _frontier_8884 = glam_release!(_frontier_8884, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8923, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_306dfa46994b450baf391a77299a41aa(__frontier_8884_alt_8915, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_use_dense_8923, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, _frontier_8884, finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1))
                        else
                            __frontier_8884_to_sparse_8924 = glam_release!(__frontier_8884_to_sparse_8924, glam_args)
                        end
                    else
                        __frontier_8884_in_dense_8918 = glam_release!(__frontier_8884_in_dense_8918, glam_args)
                        __unvisited_alt_8902_stored_8955 = glam_dimension_size(_unvisited_alt_8902, 1)
                        _frontier_8884 = glam_release!(_frontier_8884, glam_args)
                        _push_pull_cost_8958 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8959 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8960 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _push_pull_condition_8960, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_ca4257da34ba48f9bb184bdcbc71ddc0(_frontier_alt_8894, _unvisited_alt_8902, _G_T_8935, __unvisited_alt_8902_stored_8955, __G_T_8954_stored_8956, G, _G_stored_8937, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _frontier_in_dense_8897, _unvisited_in_dense_8905, frontier, level, level_idx, unvisited, _push_pull_cost_8958, _push_pull_cost_8959, _push_pull_condition_8960)
                        __unvisited_alt_8902_stored_8955 = glam_release!(__unvisited_alt_8902_stored_8955, glam_args)
                        _push_pull_cost_8958 = glam_release!(_push_pull_cost_8958, glam_args)
                        _push_pull_cost_8959 = glam_release!(_push_pull_cost_8959, glam_args)
                        if _push_pull_condition_8960[]
                            _push_pull_condition_8960 = glam_release!(_push_pull_condition_8960, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8894, 0), finch_size(_G_T_8935, 0), ))
                            _short_circuit_10911 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_2e623a79c3ba45e99a7e6786103ca110(_frontier_alt_8894, _G_T_8935, _unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_stored_8937, _frontier_in_dense_8897, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, _frontier_8884, _short_circuit_10911, finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1), finch_size(_G_T_8935, 0))
                            _short_circuit_10911 = glam_release!(_short_circuit_10911, glam_args)
                        else
                            _push_pull_condition_8960 = glam_release!(_push_pull_condition_8960, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8894, 0), finch_size(G, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_38e9c94cbc2f454e9ac51606cc90c8b7(_frontier_alt_8894, G, _unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_in_dense_8897, _unvisited_in_dense_8905, frontier, level, level_idx, unvisited, _frontier_8884, finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1), finch_size(G, 1))
                        end
                        __frontier_8884_stored_8926 = glam_dimension_size(_frontier_8884, 1)
                        __frontier_8884_use_dense_8923 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8923, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_2e6e2c4787054fa993d5e2f6f3e8681e(__frontier_8884_stored_8926, _frontier_8884, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_use_dense_8923)
                        __frontier_8884_stored_8926 = glam_release!(__frontier_8884_stored_8926, glam_args)
                        if __frontier_8884_use_dense_8923[]
                            __frontier_8884_alt_8915 = glam_release!(__frontier_8884_alt_8915, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8923, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_7da7ba607a354deb85763f2b26d579e2(_frontier_8884, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_use_dense_8923, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_alt_8915, finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1))
                        end
                    end
                    __frontier_8884_in_dense_8918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_f8ab81abeae745f5b8c966b1544f2f43(__frontier_8884_use_dense_8923, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_in_dense_8918)
                    __frontier_8884_use_dense_8923 = glam_release!(__frontier_8884_use_dense_8923, glam_args)
                end
            else
                (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_149b95e19a814a2ca664472ed0280cdf(level, frontier, level_idx, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, unvisited, finch_size(frontier, 0), finch_size(frontier, 1))
                if _unvisited_in_dense_8905[]
                    _unvisited_in_dense_8905 = glam_release!(_unvisited_in_dense_8905, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
                    _unvisited_nnz_8912 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _unvisited_use_dense_8910 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_8911 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_to_sparse_8911, _unvisited_use_dense_8910, G, frontier, level, level_idx, unvisited, ) = kernel_71529c876b1e4fdcb8338bcfa6479c4d(level, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, G, frontier, level_idx, unvisited, _unvisited_nnz_8912, _unvisited_use_dense_8910, _unvisited_to_sparse_8911, finch_size(level, 0), finch_size(level, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
                    _unvisited_nnz_8912 = glam_release!(_unvisited_nnz_8912, glam_args)
                    if _unvisited_to_sparse_8911[]
                        _unvisited_to_sparse_8911 = glam_release!(_unvisited_to_sparse_8911, glam_args)
                        _unvisited_alt_8902 = glam_release!(_unvisited_alt_8902, glam_args)
                        _unvisited_alt_8902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_use_dense_8910, G, frontier, level, level_idx, unvisited, ) = kernel_994806d4b68347d8aef2457422a24323(unvisited, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_use_dense_8910, G, frontier, level, level_idx, _unvisited_alt_8902, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_8911 = glam_release!(_unvisited_to_sparse_8911, glam_args)
                    end
                else
                    _unvisited_in_dense_8905 = glam_release!(_unvisited_in_dense_8905, glam_args)
                    _unvisited_alt_8902 = glam_release!(_unvisited_alt_8902, glam_args)
                    _unvisited_alt_8902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, G, frontier, level, level_idx, unvisited, ) = kernel_667e82d26da2452ea6fa1528bac09d23(level, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, G, frontier, level_idx, unvisited, _unvisited_alt_8902, finch_size(level, 0), finch_size(level, 1))
                    _unvisited_stored_8913 = glam_dimension_size(_unvisited_alt_8902, 1)
                    _unvisited_use_dense_8910 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_use_dense_8910, G, frontier, level, level_idx, unvisited, ) = kernel_7eb6a089c3d1410a825ed60ec9f9f1d8(_unvisited_stored_8913, _unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_8910)
                    _unvisited_stored_8913 = glam_release!(_unvisited_stored_8913, glam_args)
                    if _unvisited_use_dense_8910[]
                        unvisited = glam_release!(unvisited, glam_args)
                        unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_unvisited_alt_8902, 0), finch_size(_unvisited_alt_8902, 1), ))
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_use_dense_8910, G, frontier, level, level_idx, unvisited, ) = kernel_2d1137e89cc9488e8ffed3d7a3628ed0(_unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_use_dense_8910, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_8902, 0), finch_size(_unvisited_alt_8902, 1))
                    end
                end
                _unvisited_in_dense_8905 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, _unvisited_use_dense_8910, G, frontier, level, level_idx, unvisited, ) = kernel_d37779401b754eb895c3418faadd728c(_unvisited_use_dense_8910, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_8905)
                if _unvisited_use_dense_8910[]
                    _unvisited_use_dense_8910 = glam_release!(_unvisited_use_dense_8910, glam_args)
                    if __frontier_8884_in_dense_8918[]
                        __frontier_8884_in_dense_8918 = glam_release!(__frontier_8884_in_dense_8918, glam_args)
                        _frontier_stored_8962 = glam_dimension_size(frontier, 1)
                        __frontier_8884_alt_8915 = glam_release!(__frontier_8884_alt_8915, glam_args)
                        _push_pull_cost_8965 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8966 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8967 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _push_pull_condition_8967, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_4e5564db90cf4640985dfae799a2fb44(frontier, unvisited, _G_T_8935, _frontier_stored_8962, __G_T_8961_stored_8963, G, _G_stored_8937, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, level, level_idx, _push_pull_cost_8965, _push_pull_cost_8966, _push_pull_condition_8967)
                        _frontier_stored_8962 = glam_release!(_frontier_stored_8962, glam_args)
                        _push_pull_cost_8965 = glam_release!(_push_pull_cost_8965, glam_args)
                        _push_pull_cost_8966 = glam_release!(_push_pull_cost_8966, glam_args)
                        if _push_pull_condition_8967[]
                            _push_pull_condition_8967 = glam_release!(_push_pull_condition_8967, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(_G_T_8935, 0), ))
                            _short_circuit_11684 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_de2cdf6cbb7647a08eaaf18b603e8729(frontier, _G_T_8935, unvisited, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, level, level_idx, __frontier_8884_alt_8915, _short_circuit_11684, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8935, 0))
                            _short_circuit_11684 = glam_release!(_short_circuit_11684, glam_args)
                        else
                            _push_pull_condition_8967 = glam_release!(_push_pull_condition_8967, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_fbccfbda6e7c40e69a4c40ba264f65cb(frontier, G, unvisited, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, level, level_idx, __frontier_8884_alt_8915, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        end
                        __frontier_8884_nnz_8929 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8884_use_dense_8927 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8884_to_sparse_8928 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_to_sparse_8928, __frontier_8884_use_dense_8927, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_94e656c488374f09968b09802e998a98(__frontier_8884_alt_8915, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_nnz_8929, __frontier_8884_use_dense_8927, __frontier_8884_to_sparse_8928, finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1))
                        __frontier_8884_nnz_8929 = glam_release!(__frontier_8884_nnz_8929, glam_args)
                        if __frontier_8884_to_sparse_8928[]
                            __frontier_8884_to_sparse_8928 = glam_release!(__frontier_8884_to_sparse_8928, glam_args)
                            _frontier_8884 = glam_release!(_frontier_8884, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8927, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_306dfa46994b450baf391a77299a41aa(__frontier_8884_alt_8915, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_use_dense_8927, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, _frontier_8884, finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1))
                        else
                            __frontier_8884_to_sparse_8928 = glam_release!(__frontier_8884_to_sparse_8928, glam_args)
                        end
                    else
                        __frontier_8884_in_dense_8918 = glam_release!(__frontier_8884_in_dense_8918, glam_args)
                        _frontier_stored_8969 = glam_dimension_size(frontier, 1)
                        _frontier_8884 = glam_release!(_frontier_8884, glam_args)
                        _push_pull_cost_8972 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8973 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8974 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _push_pull_condition_8974, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_bfa0bc0a07604302be32f9aad4188035(frontier, unvisited, _G_T_8935, _frontier_stored_8969, __G_T_8968_stored_8970, G, _G_stored_8937, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, level, level_idx, _push_pull_cost_8972, _push_pull_cost_8973, _push_pull_condition_8974)
                        _frontier_stored_8969 = glam_release!(_frontier_stored_8969, glam_args)
                        _push_pull_cost_8972 = glam_release!(_push_pull_cost_8972, glam_args)
                        _push_pull_cost_8973 = glam_release!(_push_pull_cost_8973, glam_args)
                        if _push_pull_condition_8974[]
                            _push_pull_condition_8974 = glam_release!(_push_pull_condition_8974, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_8935, 0), ))
                            _short_circuit_12009 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_4c9c3726626d43a18b3efa4308ff404d(frontier, _G_T_8935, unvisited, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, level, level_idx, _frontier_8884, _short_circuit_12009, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8935, 0))
                            _short_circuit_12009 = glam_release!(_short_circuit_12009, glam_args)
                        else
                            _push_pull_condition_8974 = glam_release!(_push_pull_condition_8974, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_43efd83142dd4d849d218c90e5d3c9c6(frontier, G, unvisited, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, level, level_idx, _frontier_8884, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        end
                        __frontier_8884_stored_8930 = glam_dimension_size(_frontier_8884, 1)
                        __frontier_8884_use_dense_8927 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8927, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_2e6e2c4787054fa993d5e2f6f3e8681e(__frontier_8884_stored_8930, _frontier_8884, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_use_dense_8927)
                        __frontier_8884_stored_8930 = glam_release!(__frontier_8884_stored_8930, glam_args)
                        if __frontier_8884_use_dense_8927[]
                            __frontier_8884_alt_8915 = glam_release!(__frontier_8884_alt_8915, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8927, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_7da7ba607a354deb85763f2b26d579e2(_frontier_8884, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_use_dense_8927, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_alt_8915, finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1))
                        end
                    end
                    __frontier_8884_in_dense_8918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_f8ab81abeae745f5b8c966b1544f2f43(__frontier_8884_use_dense_8927, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_in_dense_8918)
                    __frontier_8884_use_dense_8927 = glam_release!(__frontier_8884_use_dense_8927, glam_args)
                else
                    _unvisited_use_dense_8910 = glam_release!(_unvisited_use_dense_8910, glam_args)
                    if __frontier_8884_in_dense_8918[]
                        __frontier_8884_in_dense_8918 = glam_release!(__frontier_8884_in_dense_8918, glam_args)
                        __unvisited_alt_8902_stored_8976 = glam_dimension_size(_unvisited_alt_8902, 1)
                        __frontier_8884_alt_8915 = glam_release!(__frontier_8884_alt_8915, glam_args)
                        _frontier_stored_8977 = glam_dimension_size(frontier, 1)
                        _push_pull_cost_8980 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8981 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8982 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _push_pull_condition_8982, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_18db3080e9994802b84d0a270ca5a1a0(frontier, _unvisited_alt_8902, _G_T_8935, __unvisited_alt_8902_stored_8976, _frontier_stored_8977, __G_T_8975_stored_8978, G, _G_stored_8937, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8983_stored_8986, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_in_dense_8905, level, level_idx, unvisited, _push_pull_cost_8980, _push_pull_cost_8981, _push_pull_condition_8982)
                        __unvisited_alt_8902_stored_8976 = glam_release!(__unvisited_alt_8902_stored_8976, glam_args)
                        _frontier_stored_8977 = glam_release!(_frontier_stored_8977, glam_args)
                        _push_pull_cost_8980 = glam_release!(_push_pull_cost_8980, glam_args)
                        _push_pull_cost_8981 = glam_release!(_push_pull_cost_8981, glam_args)
                        if _push_pull_condition_8982[]
                            _push_pull_condition_8982 = glam_release!(_push_pull_condition_8982, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(_G_T_8935, 0), ))
                            _short_circuit_12396 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_30e5d4ef2544486ea109b44c59f7986f(frontier, _G_T_8935, _unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_in_dense_8905, G, level, level_idx, unvisited, __frontier_8884_alt_8915, _short_circuit_12396, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8935, 0))
                            _short_circuit_12396 = glam_release!(_short_circuit_12396, glam_args)
                        else
                            _push_pull_condition_8982 = glam_release!(_push_pull_condition_8982, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_e6036544305c43eeb1f1d27773c5cf11(frontier, G, _unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_in_dense_8905, level, level_idx, unvisited, __frontier_8884_alt_8915, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        end
                        __frontier_8884_nnz_8933 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_8884_use_dense_8931 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_8884_to_sparse_8932 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_to_sparse_8932, __frontier_8884_use_dense_8931, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_94e656c488374f09968b09802e998a98(__frontier_8884_alt_8915, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_nnz_8933, __frontier_8884_use_dense_8931, __frontier_8884_to_sparse_8932, finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1))
                        __frontier_8884_nnz_8933 = glam_release!(__frontier_8884_nnz_8933, glam_args)
                        if __frontier_8884_to_sparse_8932[]
                            __frontier_8884_to_sparse_8932 = glam_release!(__frontier_8884_to_sparse_8932, glam_args)
                            _frontier_8884 = glam_release!(_frontier_8884, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8931, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_306dfa46994b450baf391a77299a41aa(__frontier_8884_alt_8915, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_use_dense_8931, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, _frontier_8884, finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1))
                        else
                            __frontier_8884_to_sparse_8932 = glam_release!(__frontier_8884_to_sparse_8932, glam_args)
                        end
                    else
                        __frontier_8884_in_dense_8918 = glam_release!(__frontier_8884_in_dense_8918, glam_args)
                        __unvisited_alt_8902_stored_8984 = glam_dimension_size(_unvisited_alt_8902, 1)
                        _frontier_8884 = glam_release!(_frontier_8884, glam_args)
                        _frontier_stored_8985 = glam_dimension_size(frontier, 1)
                        _push_pull_cost_8988 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_8989 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_8990 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _push_pull_condition_8990, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_0252d7f1b70b424c8cdaafb105d92152(frontier, _unvisited_alt_8902, _G_T_8935, __unvisited_alt_8902_stored_8984, _frontier_stored_8985, __G_T_8983_stored_8986, G, _G_stored_8937, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __frontier_8884_alt_8915, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_in_dense_8905, level, level_idx, unvisited, _push_pull_cost_8988, _push_pull_cost_8989, _push_pull_condition_8990)
                        __unvisited_alt_8902_stored_8984 = glam_release!(__unvisited_alt_8902_stored_8984, glam_args)
                        _frontier_stored_8985 = glam_release!(_frontier_stored_8985, glam_args)
                        _push_pull_cost_8988 = glam_release!(_push_pull_cost_8988, glam_args)
                        _push_pull_cost_8989 = glam_release!(_push_pull_cost_8989, glam_args)
                        if _push_pull_condition_8990[]
                            _push_pull_condition_8990 = glam_release!(_push_pull_condition_8990, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_8935, 0), ))
                            _short_circuit_12723 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_f5228536dc8243e0922ae5b4f54ff129(frontier, _G_T_8935, _unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_in_dense_8905, G, level, level_idx, unvisited, _frontier_8884, _short_circuit_12723, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_8935, 0))
                            _short_circuit_12723 = glam_release!(_short_circuit_12723, glam_args)
                        else
                            _push_pull_condition_8990 = glam_release!(_push_pull_condition_8990, glam_args)
                            _frontier_8884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_58e09035d54b45f2a043f078544a13a7(frontier, G, _unvisited_alt_8902, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_in_dense_8905, level, level_idx, unvisited, _frontier_8884, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        end
                        __frontier_8884_stored_8934 = glam_dimension_size(_frontier_8884, 1)
                        __frontier_8884_use_dense_8931 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8931, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_2e6e2c4787054fa993d5e2f6f3e8681e(__frontier_8884_stored_8934, _frontier_8884, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_use_dense_8931)
                        __frontier_8884_stored_8934 = glam_release!(__frontier_8884_stored_8934, glam_args)
                        if __frontier_8884_use_dense_8931[]
                            __frontier_8884_alt_8915 = glam_release!(__frontier_8884_alt_8915, glam_args)
                            __frontier_8884_alt_8915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1), ))
                            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_use_dense_8931, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_7da7ba607a354deb85763f2b26d579e2(_frontier_8884, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_use_dense_8931, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_alt_8915, finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1))
                        end
                    end
                    __frontier_8884_in_dense_8918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_f8ab81abeae745f5b8c966b1544f2f43(__frontier_8884_use_dense_8931, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, __frontier_8884_in_dense_8918)
                    __frontier_8884_use_dense_8931 = glam_release!(__frontier_8884_use_dense_8931, glam_args)
                end
            end
            if __frontier_8884_in_dense_8918[]
                if _frontier_in_dense_8897[]
                    _frontier_in_dense_8897 = glam_release!(_frontier_in_dense_8897, glam_args)
                    _frontier_alt_8894 = glam_release!(_frontier_alt_8894, glam_args)
                    _frontier_alt_8894 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1), ))
                    _frontier_nnz_8900 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_8898 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_8899 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_to_sparse_8899, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_0fa8fe3adbeb4f4d9a035fb215604e63(__frontier_8884_alt_8915, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, _frontier_alt_8894, _frontier_nnz_8900, _frontier_use_dense_8898, _frontier_to_sparse_8899, finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1))
                    _frontier_nnz_8900 = glam_release!(_frontier_nnz_8900, glam_args)
                    if _frontier_to_sparse_8899[]
                        _frontier_to_sparse_8899 = glam_release!(_frontier_to_sparse_8899, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1), ))
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_a4831d6d66d84234aae7bfb8d93ceac6(__frontier_8884_alt_8915, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, level, level_idx, unvisited, frontier, finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1))
                    else
                        _frontier_to_sparse_8899 = glam_release!(_frontier_to_sparse_8899, glam_args)
                    end
                else
                    _frontier_in_dense_8897 = glam_release!(_frontier_in_dense_8897, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1), ))
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_bcb4044398d442fd99cab14bbb0c738c(__frontier_8884_alt_8915, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _unvisited_alt_8902, _unvisited_in_dense_8905, G, level, level_idx, unvisited, frontier, finch_size(__frontier_8884_alt_8915, 0), finch_size(__frontier_8884_alt_8915, 1))
                    _frontier_stored_8901 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_8898 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_e77b2c55aa614c9a813575f31ea68cdf(_frontier_stored_8901, frontier, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _unvisited_alt_8902, _unvisited_in_dense_8905, G, level, level_idx, unvisited, _frontier_use_dense_8898)
                    _frontier_stored_8901 = glam_release!(_frontier_stored_8901, glam_args)
                    if _frontier_use_dense_8898[]
                        _frontier_alt_8894 = glam_release!(_frontier_alt_8894, glam_args)
                        _frontier_alt_8894 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(frontier, 1), ))
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_85366f9266af4e729331f5fd7113bec0(frontier, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, level, level_idx, unvisited, _frontier_alt_8894, finch_size(frontier, 0), finch_size(frontier, 1))
                    end
                end
            else
                if _frontier_in_dense_8897[]
                    _frontier_in_dense_8897 = glam_release!(_frontier_in_dense_8897, glam_args)
                    _frontier_alt_8894 = glam_release!(_frontier_alt_8894, glam_args)
                    _frontier_alt_8894 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1), ))
                    _frontier_nnz_8900 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_8898 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_8899 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_to_sparse_8899, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_b2b7b34230f045848e77b8cbbc5e7c0f(_frontier_8884, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, _frontier_alt_8894, _frontier_nnz_8900, _frontier_use_dense_8898, _frontier_to_sparse_8899, finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1), finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1))
                    _frontier_nnz_8900 = glam_release!(_frontier_nnz_8900, glam_args)
                    if _frontier_to_sparse_8899[]
                        _frontier_to_sparse_8899 = glam_release!(_frontier_to_sparse_8899, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1), ))
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_7064ce9388f0435ea5195483f611f48d(_frontier_alt_8894, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1))
                    else
                        _frontier_to_sparse_8899 = glam_release!(_frontier_to_sparse_8899, glam_args)
                    end
                else
                    _frontier_in_dense_8897 = glam_release!(_frontier_in_dense_8897, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1), ))
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_3723fb7e23974c2e957971c1a593fc8b(_frontier_8884, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_alt_8894, _unvisited_alt_8902, _unvisited_in_dense_8905, G, level, level_idx, unvisited, frontier, finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1))
                    _frontier_stored_8901 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_8898 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_e77b2c55aa614c9a813575f31ea68cdf(_frontier_stored_8901, frontier, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _unvisited_alt_8902, _unvisited_in_dense_8905, G, level, level_idx, unvisited, _frontier_use_dense_8898)
                    _frontier_stored_8901 = glam_release!(_frontier_stored_8901, glam_args)
                    if _frontier_use_dense_8898[]
                        _frontier_alt_8894 = glam_release!(_frontier_alt_8894, glam_args)
                        _frontier_alt_8894 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1), ))
                        (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_1957153675eb49d9ad6579b4afe6b297(_frontier_8884, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, _frontier_alt_8894, finch_size(_frontier_8884, 0), finch_size(_frontier_8884, 1))
                    end
                end
            end
            _frontier_in_dense_8897 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _frontier_use_dense_8898, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, ) = kernel_e318cbec17684678ab2cd86a69b3ce21(_frontier_use_dense_8898, level_idx, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, unvisited, _frontier_in_dense_8897)
            if _frontier_use_dense_8898[]
                _frontier_use_dense_8898 = glam_release!(_frontier_use_dense_8898, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_2a74b5a7fbd44ca1b4539951f4e000c5(_frontier_alt_8894, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, unvisited, nonempty, finch_size(_frontier_alt_8894, 0), finch_size(_frontier_alt_8894, 1))
            else
                _frontier_use_dense_8898 = glam_release!(_frontier_use_dense_8898, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_0dc1024688b344d2a826cb8704a9a94b(frontier, __G_T_8935_stored_8936, __G_T_8941_stored_8942, __G_T_8947_stored_8949, __G_T_8954_stored_8956, __G_T_8961_stored_8963, __G_T_8968_stored_8970, __G_T_8975_stored_8978, __G_T_8983_stored_8986, __frontier_8884_alt_8915, __frontier_8884_in_dense_8918, _G_T_8935, _G_stored_8937, _frontier_8884, _frontier_alt_8894, _frontier_in_dense_8897, _unvisited_alt_8902, _unvisited_in_dense_8905, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_8884_alt_8915 = glam_release!(__frontier_8884_alt_8915, glam_args)
    _frontier_8884 = glam_release!(_frontier_8884, glam_args)
    _frontier_alt_8894 = glam_release!(_frontier_alt_8894, glam_args)
    _unvisited_alt_8902 = glam_release!(_unvisited_alt_8902, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_8897[]
        _frontier_in_dense_8897 = glam_release!(_frontier_in_dense_8897, glam_args)
    else
        _frontier_in_dense_8897 = glam_release!(_frontier_in_dense_8897, glam_args)
    end
    _unvisited_in_alt_8914 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_8884_in_dense_8918, _unvisited_in_alt_8914, level, ) = kernel_b72323c69d5a4b4896e7650e4195a497(_unvisited_in_dense_8905, __frontier_8884_in_dense_8918, level, _unvisited_in_alt_8914)
    _unvisited_in_dense_8905 = glam_release!(_unvisited_in_dense_8905, glam_args)
    if _unvisited_in_alt_8914[]
        _unvisited_in_alt_8914 = glam_release!(_unvisited_in_alt_8914, glam_args)
    else
        _unvisited_in_alt_8914 = glam_release!(_unvisited_in_alt_8914, glam_args)
    end
    if __frontier_8884_in_dense_8918[]
        __frontier_8884_in_dense_8918 = glam_release!(__frontier_8884_in_dense_8918, glam_args)
    else
        __frontier_8884_in_dense_8918 = glam_release!(__frontier_8884_in_dense_8918, glam_args)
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
