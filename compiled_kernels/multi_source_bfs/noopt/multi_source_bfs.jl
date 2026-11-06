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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#6179 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6180 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6179, #init_arg#6180, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_cba9e42717fb4551a79d09e041f9debd(v0,v1,v2,v3)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#6181 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6182 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6181, #init_arg#6182, G, S, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_81d505a3712449ee9765c5b60df1b73a(v0,v1,v2,v3,v4)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v1,0)
        return v3,v4,v1,v0,v2
    end
end)

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#6183 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6184 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6183, #init_arg#6184, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_aeb701a3167d4aa599208ed99389a578(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v17,v18)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #init_arg#6187 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6188 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#6176, #init_arg#6187, #init_arg#6188, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_6976ada4054d41feac4847d4afd6a39a(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v7,v8,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 4
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#6195 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6196 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #init_arg#6195, #init_arg#6196, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_e5e19b67ff9844ca87e42cc617bce8d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= false
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v8,v9,v10,v3,v4,v5,v6,v7,v0
    end
end)

# block kernel 5
# arguments: #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#6203 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6204 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#6186, #frontier_in_dense#6189, #init_arg#6203, #init_arg#6204, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_a78fbf046dc945659111bc3e856ee973(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= false
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v11,v12,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 6
# arguments: ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_caf0c58de81f4fb391989346cdafb67a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= false
        return v0,v11,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 7
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_33b6473e03e141909902c73b5ddc0f4b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16,v20,v27,v28)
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
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_a656b424ee7441f2be66536fb3438a4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= (v1[v29,v28] * v2[])
            end
        end
        return v3,v4,v5,v1,v6,v7,v8,v9,v10,v0,v2,v11
    end
end)

# block kernel 9
# arguments: #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_use_dense#6198, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_f6d5bd5b83cd4ce3ae64a5c592d23f73(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= v1[v29,v28]
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= true
        return v2,v3,v4,v1,v5,v0,v11,v6,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_9cadb7439db34d789e3fb17dc1acd5d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13,v14)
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
# arguments: #visited_stored#6199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_use_dense#6198, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_e7cad56ddce8417097ad0e42df09d44b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v12,v8,v9,v10,v11,v1
    end
end)

# block kernel 12
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_use_dense#6198, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_dd6a7a9c3db341c4a214f3bde568a0f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #visited_use_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, #visited_use_dense#6198, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_0794623e5da8486f805be5170358b8cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v12,v0,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_nnz#6208 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6176_use_dense#6206 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6176_to_sparse#6207 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_to_sparse#6207, ##frontier#6176_use_dense#6206, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_03e1e7d483d5415eb57da47fe96cb08e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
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
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 15
# arguments: ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6206 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6206, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_7a96e77fcd5d49f5ba1a827b04d1212e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_8de21e73bd2244cbb3a87b11a6eb7168(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: ##frontier#6176_stored#6209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6206 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6206, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_f0618131f2f447e39a5201010f8e230c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v12,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 18
# arguments: #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6206 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6206, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_06c80c3ce1494601a5e763842c18e846(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: ##frontier#6176_use_dense#6206 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_0bf14c7e7007403ab0d7530bc1336f7f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 20
# arguments: #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_nnz#6212 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6176_use_dense#6210 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6176_to_sparse#6211 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_to_sparse#6211, ##frontier#6176_use_dense#6210, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_81ef9bf0776345c097c582dc2f42ebf0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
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
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 21
# arguments: ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6210 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6210, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_7a96e77fcd5d49f5ba1a827b04d1212e

# block kernel 22
# arguments: #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_f277461e6d4f4bd6915389a3b1e7b602(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: ##frontier#6176_stored#6213 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6210 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6210, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_f0618131f2f447e39a5201010f8e230c

# block kernel 24
# arguments: #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6210 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6210, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_06c80c3ce1494601a5e763842c18e846

# block kernel 25
# arguments: ##frontier#6176_use_dense#6210 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_0bf14c7e7007403ab0d7530bc1336f7f

# block kernel 26
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_94e1bf04b66e4b63b370d17cabbbe9e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= (v1[v29,v28] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v0,v2,v11
    end
end)

# block kernel 27
# arguments: #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#6200 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_use_dense#6200, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_2177c1baa383416680d8d547a9ad7a44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= v1[v29,v28]
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= true
        return v2,v3,v4,v5,v6,v0,v11,v7,v1,v8,v9,v10
    end
end)

# block kernel 28
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_1760cbd610a649a78ce6e8b699e495a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13,v14)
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
# arguments: #visited_stored#6201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#6200 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_use_dense#6200, G, frontier, level, level_idx, visited
# reuses kernel_e7cad56ddce8417097ad0e42df09d44b

# block kernel 30
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#6200 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_use_dense#6200, G, frontier, level, level_idx, visited
# reuses kernel_dd6a7a9c3db341c4a214f3bde568a0f7

# block kernel 31
# arguments: #visited_use_dense#6200 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, #visited_use_dense#6200, G, frontier, level, level_idx, visited
# reuses kernel_0794623e5da8486f805be5170358b8cc

# block kernel 32
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_nnz#6216 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6176_use_dense#6214 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6176_to_sparse#6215 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_to_sparse#6215, ##frontier#6176_use_dense#6214, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_28c016b273a34bf4a9bf7647cc3d7342(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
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
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 33
# arguments: ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6214 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6214, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_7a96e77fcd5d49f5ba1a827b04d1212e

# block kernel 34
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_14ad42403f694a66af56c8d6b0c898d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: ##frontier#6176_stored#6217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6214 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6214, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_f0618131f2f447e39a5201010f8e230c

# block kernel 36
# arguments: #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6214 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6214, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_06c80c3ce1494601a5e763842c18e846

# block kernel 37
# arguments: ##frontier#6176_use_dense#6214 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_0bf14c7e7007403ab0d7530bc1336f7f

# block kernel 38
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_nnz#6220 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6176_use_dense#6218 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6176_to_sparse#6219 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_to_sparse#6219, ##frontier#6176_use_dense#6218, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_035a4c57b8a54f9a8cd93e7d77678bf3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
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
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 39
# arguments: ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6218 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6218, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_7a96e77fcd5d49f5ba1a827b04d1212e

# block kernel 40
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_00ef274db78d4bfba2ab1076ad2ffdce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: ##frontier#6176_stored#6221 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6218 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6218, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_f0618131f2f447e39a5201010f8e230c

# block kernel 42
# arguments: #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_use_dense#6218 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_use_dense#6218, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_06c80c3ce1494601a5e763842c18e846

# block kernel 43
# arguments: ##frontier#6176_use_dense#6218 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_0bf14c7e7007403ab0d7530bc1336f7f

# block kernel 44
# arguments: ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#6192 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#6190 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#6191 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_to_sparse#6191, #frontier_use_dense#6190, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_10bae4b68e3b44f08de00b2acac0fd4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v1,v2,v10,v13,v12,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 45
# arguments: ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6190 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_use_dense#6190, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_9917682230cd45ebb7deddd836ccd505(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_de1c9630ab6c4ec691afbae3a22c3294(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #frontier_stored#6193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6190 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_use_dense#6190, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_bd9ed5769de14d73879096799260fac0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v12,v6,v7,v8,v1,v9,v10,v11
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6190 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_use_dense#6190, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_9e7723f75f3b462192d05cdb986b97c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#6192 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#6190 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#6191 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_to_sparse#6191, #frontier_use_dense#6190, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_ce2c8870640d410cb169ea0d0d7a173a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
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
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v1,v2,v0,v10,v13,v12,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 50
# arguments: #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6190 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_use_dense#6190, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_7a5c32cf372a4ff5b10a8d0292891437(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_9e87d2f4db424185b8eddea29f151d3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #frontier_stored#6193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6190 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_use_dense#6190, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
# reuses kernel_bd9ed5769de14d73879096799260fac0

# block kernel 53
# arguments: #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_use_dense#6190 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_use_dense#6190, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_ccb1e6fe4f2f452f9f8be4b7cc73a882(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #frontier_use_dense#6190 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #frontier_use_dense#6190, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_e8a9142937b6447789874b8bf3e58d37(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v12,v0,v6,v7,v8,v9,v10,v1,v11
    end
end)

# block kernel 55
# arguments: #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_272c93d17c10486db3f148299fcb46a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_alt#6202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6176_in_dense#6205 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6189 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6194 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6197 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6176_alt#6202, ##frontier#6176_in_dense#6205, #frontier#6176, #frontier_alt#6186, #frontier_in_dense#6189, #visited_alt#6194, #visited_in_dense#6197, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_3abe969bb2d04a1596dd3ab8da62f650(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
    local _init_arg_6179, _init_arg_6180, level, _init_arg_6181, _init_arg_6182, visited, frontier, level_idx, nonempty, _init_arg_6183, _init_arg_6184, _frontier_6176, _init_arg_6187, _init_arg_6188, _frontier_alt_6186, _frontier_in_dense_6189, _init_arg_6195, _init_arg_6196, _visited_alt_6194, _visited_in_dense_6197, _init_arg_6203, _init_arg_6204, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _visited_use_dense_6198, _visited_stored_6199, __frontier_6176_nnz_6208, __frontier_6176_use_dense_6206, __frontier_6176_to_sparse_6207, __frontier_6176_stored_6209, __frontier_6176_nnz_6212, __frontier_6176_use_dense_6210, __frontier_6176_to_sparse_6211, __frontier_6176_stored_6213, _visited_use_dense_6200, _visited_stored_6201, __frontier_6176_nnz_6216, __frontier_6176_use_dense_6214, __frontier_6176_to_sparse_6215, __frontier_6176_stored_6217, __frontier_6176_nnz_6220, __frontier_6176_use_dense_6218, __frontier_6176_to_sparse_6219, __frontier_6176_stored_6221, _frontier_nnz_6192, _frontier_use_dense_6190, _frontier_to_sparse_6191, _frontier_stored_6193
    glam_args = (G, S, )
    _init_arg_6179 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6180 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6179, _init_arg_6180, G, S, ) = kernel_cba9e42717fb4551a79d09e041f9debd(S, G, _init_arg_6179, _init_arg_6180)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_6179[]) * Int(_init_arg_6180[]))), Int(_init_arg_6180[])), Int(_init_arg_6179[])))
    _init_arg_6179 = glam_release!(_init_arg_6179, glam_args)
    _init_arg_6180 = glam_release!(_init_arg_6180, glam_args)
    _init_arg_6181 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6182 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6181, _init_arg_6182, G, S, level, ) = kernel_81d505a3712449ee9765c5b60df1b73a(S, G, level, _init_arg_6181, _init_arg_6182)
    visited = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6181[]) * Int(_init_arg_6182[]))), Int(_init_arg_6182[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_6181[]) + 1)), zeros(Bool, Int(_init_arg_6181[]) * Int(_init_arg_6182[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_6181[])))
    _init_arg_6181 = glam_release!(_init_arg_6181, glam_args)
    _init_arg_6182 = glam_release!(_init_arg_6182, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_6183 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6184 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6183, _init_arg_6184, G, frontier, level, level_idx, nonempty, visited, ) = kernel_aeb701a3167d4aa599208ed99389a578(S, G, level, visited, frontier, level_idx, nonempty, _init_arg_6183, _init_arg_6184, finch_size(S, 0), finch_size(S, 1), finch_size(frontier, 0), finch_size(frontier, 1))
    _frontier_6176 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6183[]) * Int(_init_arg_6184[]))), Int(_init_arg_6184[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_6183[]) + 1)), zeros(Bool, Int(_init_arg_6183[]) * Int(_init_arg_6184[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_6183[])))
    _init_arg_6183 = glam_release!(_init_arg_6183, glam_args)
    _init_arg_6184 = glam_release!(_init_arg_6184, glam_args)
    _init_arg_6187 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6188 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_6176, _init_arg_6187, _init_arg_6188, G, frontier, level, level_idx, nonempty, visited, ) = kernel_6976ada4054d41feac4847d4afd6a39a(frontier, _frontier_6176, G, level, level_idx, nonempty, visited, _init_arg_6187, _init_arg_6188)
    _frontier_alt_6186 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6187[]) * Int(_init_arg_6188[]))), Int(_init_arg_6188[])), Int(_init_arg_6187[])))
    _init_arg_6187 = glam_release!(_init_arg_6187, glam_args)
    _init_arg_6188 = glam_release!(_init_arg_6188, glam_args)
    _frontier_in_dense_6189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_6195 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6196 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _init_arg_6195, _init_arg_6196, G, frontier, level, level_idx, nonempty, visited, ) = kernel_e5e19b67ff9844ca87e42cc617bce8d5(visited, _frontier_6176, _frontier_alt_6186, G, frontier, level, level_idx, nonempty, _frontier_in_dense_6189, _init_arg_6195, _init_arg_6196)
    _visited_alt_6194 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6195[]) * Int(_init_arg_6196[]))), Int(_init_arg_6196[])), Int(_init_arg_6195[])))
    _init_arg_6195 = glam_release!(_init_arg_6195, glam_args)
    _init_arg_6196 = glam_release!(_init_arg_6196, glam_args)
    _visited_in_dense_6197 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_6203 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6204 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_6186, _frontier_in_dense_6189, _init_arg_6203, _init_arg_6204, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, nonempty, visited, ) = kernel_a78fbf046dc945659111bc3e856ee973(_frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_6197, _init_arg_6203, _init_arg_6204)
    _frontier_6176 = glam_release!(_frontier_6176, glam_args)
    __frontier_6176_alt_6202 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6203[]) * Int(_init_arg_6204[]))), Int(_init_arg_6204[])), Int(_init_arg_6203[])))
    _init_arg_6203 = glam_release!(_init_arg_6203, glam_args)
    _init_arg_6204 = glam_release!(_init_arg_6204, glam_args)
    __frontier_6176_in_dense_6205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, nonempty, visited, ) = kernel_caf0c58de81f4fb391989346cdafb67a(__frontier_6176_alt_6202, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, nonempty, visited, __frontier_6176_in_dense_6205)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        _frontier_6176 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
        nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, nonempty, visited, ) = kernel_33b6473e03e141909902c73b5ddc0f4b(level, frontier, level_idx, visited, G, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, _frontier_6176, nonempty, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1))
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_6189[]
                (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_a656b424ee7441f2be66536fb3438a4d(level, _frontier_alt_6186, level_idx, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, visited, finch_size(_frontier_alt_6186, 0), finch_size(_frontier_alt_6186, 1))
                if _visited_in_dense_6197[]
                    _visited_in_dense_6197 = glam_release!(_visited_in_dense_6197, glam_args)
                    _visited_use_dense_6198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_use_dense_6198, G, frontier, level, level_idx, visited, ) = kernel_f6d5bd5b83cd4ce3ae64a5c592d23f73(_visited_alt_6194, _frontier_alt_6186, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_in_dense_6189, G, frontier, level, level_idx, visited, _visited_use_dense_6198, finch_size(_frontier_alt_6186, 0), finch_size(_frontier_alt_6186, 1))
                else
                    _visited_in_dense_6197 = glam_release!(_visited_in_dense_6197, glam_args)
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, G, frontier, level, level_idx, visited, ) = kernel_9cadb7439db34d789e3fb17dc1acd5d7(visited, _frontier_alt_6186, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_in_dense_6189, _visited_alt_6194, G, frontier, level, level_idx, finch_size(_frontier_alt_6186, 0), finch_size(_frontier_alt_6186, 1))
                    _visited_stored_6199 = glam_dimension_size(visited, 1)
                    _visited_use_dense_6198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_use_dense_6198, G, frontier, level, level_idx, visited, ) = kernel_e7cad56ddce8417097ad0e42df09d44b(_visited_stored_6199, visited, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, G, frontier, level, level_idx, _visited_use_dense_6198)
                    _visited_stored_6199 = glam_release!(_visited_stored_6199, glam_args)
                    if _visited_use_dense_6198[]
                        _visited_alt_6194 = glam_release!(_visited_alt_6194, glam_args)
                        _visited_alt_6194 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_use_dense_6198, G, frontier, level, level_idx, visited, ) = kernel_dd6a7a9c3db341c4a214f3bde568a0f7(visited, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_use_dense_6198, G, frontier, level, level_idx, _visited_alt_6194, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
                _visited_in_dense_6197 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, _visited_use_dense_6198, G, frontier, level, level_idx, visited, ) = kernel_0794623e5da8486f805be5170358b8cc(_visited_use_dense_6198, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, G, frontier, level, level_idx, visited, _visited_in_dense_6197)
                if _visited_use_dense_6198[]
                    _visited_use_dense_6198 = glam_release!(_visited_use_dense_6198, glam_args)
                    if __frontier_6176_in_dense_6205[]
                        __frontier_6176_in_dense_6205 = glam_release!(__frontier_6176_in_dense_6205, glam_args)
                        __frontier_6176_alt_6202 = glam_release!(__frontier_6176_alt_6202, glam_args)
                        __frontier_6176_alt_6202 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_6186, 0), finch_size(G, 1), ))
                        __frontier_6176_nnz_6208 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6176_use_dense_6206 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6176_to_sparse_6207 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6176_alt_6202, __frontier_6176_to_sparse_6207, __frontier_6176_use_dense_6206, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_03e1e7d483d5415eb57da47fe96cb08e(_frontier_alt_6186, G, _visited_alt_6194, _frontier_6176, _frontier_in_dense_6189, _visited_in_dense_6197, frontier, level, level_idx, visited, __frontier_6176_alt_6202, __frontier_6176_nnz_6208, __frontier_6176_use_dense_6206, __frontier_6176_to_sparse_6207, finch_size(_frontier_alt_6186, 0), finch_size(_frontier_alt_6186, 1), finch_size(G, 1), finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1))
                        __frontier_6176_nnz_6208 = glam_release!(__frontier_6176_nnz_6208, glam_args)
                        if __frontier_6176_to_sparse_6207[]
                            __frontier_6176_to_sparse_6207 = glam_release!(__frontier_6176_to_sparse_6207, glam_args)
                            _frontier_6176 = glam_release!(_frontier_6176, glam_args)
                            _frontier_6176 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1), ))
                            (__frontier_6176_alt_6202, __frontier_6176_use_dense_6206, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_7a96e77fcd5d49f5ba1a827b04d1212e(__frontier_6176_alt_6202, __frontier_6176_use_dense_6206, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, _frontier_6176, finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1))
                        else
                            __frontier_6176_to_sparse_6207 = glam_release!(__frontier_6176_to_sparse_6207, glam_args)
                        end
                    else
                        __frontier_6176_in_dense_6205 = glam_release!(__frontier_6176_in_dense_6205, glam_args)
                        _frontier_6176 = glam_release!(_frontier_6176, glam_args)
                        _frontier_6176 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_6186, 0), finch_size(G, 1), ))
                        (__frontier_6176_alt_6202, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_8de21e73bd2244cbb3a87b11a6eb7168(_frontier_alt_6186, G, _visited_alt_6194, __frontier_6176_alt_6202, _frontier_in_dense_6189, _visited_in_dense_6197, frontier, level, level_idx, visited, _frontier_6176, finch_size(_frontier_alt_6186, 0), finch_size(_frontier_alt_6186, 1), finch_size(G, 1))
                        __frontier_6176_stored_6209 = glam_dimension_size(_frontier_6176, 1)
                        __frontier_6176_use_dense_6206 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6176_alt_6202, __frontier_6176_use_dense_6206, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_f0618131f2f447e39a5201010f8e230c(__frontier_6176_stored_6209, _frontier_6176, __frontier_6176_alt_6202, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_use_dense_6206)
                        __frontier_6176_stored_6209 = glam_release!(__frontier_6176_stored_6209, glam_args)
                        if __frontier_6176_use_dense_6206[]
                            __frontier_6176_alt_6202 = glam_release!(__frontier_6176_alt_6202, glam_args)
                            __frontier_6176_alt_6202 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1), ))
                            (__frontier_6176_alt_6202, __frontier_6176_use_dense_6206, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_06c80c3ce1494601a5e763842c18e846(_frontier_6176, __frontier_6176_use_dense_6206, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_alt_6202, finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1))
                        end
                    end
                    __frontier_6176_in_dense_6205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_0bf14c7e7007403ab0d7530bc1336f7f(__frontier_6176_use_dense_6206, __frontier_6176_alt_6202, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_in_dense_6205)
                    __frontier_6176_use_dense_6206 = glam_release!(__frontier_6176_use_dense_6206, glam_args)
                else
                    _visited_use_dense_6198 = glam_release!(_visited_use_dense_6198, glam_args)
                    if __frontier_6176_in_dense_6205[]
                        __frontier_6176_in_dense_6205 = glam_release!(__frontier_6176_in_dense_6205, glam_args)
                        __frontier_6176_alt_6202 = glam_release!(__frontier_6176_alt_6202, glam_args)
                        __frontier_6176_alt_6202 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_6186, 0), finch_size(G, 1), ))
                        __frontier_6176_nnz_6212 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6176_use_dense_6210 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6176_to_sparse_6211 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6176_alt_6202, __frontier_6176_to_sparse_6211, __frontier_6176_use_dense_6210, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_81ef9bf0776345c097c582dc2f42ebf0(_frontier_alt_6186, G, visited, _frontier_6176, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, frontier, level, level_idx, __frontier_6176_alt_6202, __frontier_6176_nnz_6212, __frontier_6176_use_dense_6210, __frontier_6176_to_sparse_6211, finch_size(_frontier_alt_6186, 0), finch_size(_frontier_alt_6186, 1), finch_size(G, 1), finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1))
                        __frontier_6176_nnz_6212 = glam_release!(__frontier_6176_nnz_6212, glam_args)
                        if __frontier_6176_to_sparse_6211[]
                            __frontier_6176_to_sparse_6211 = glam_release!(__frontier_6176_to_sparse_6211, glam_args)
                            _frontier_6176 = glam_release!(_frontier_6176, glam_args)
                            _frontier_6176 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1), ))
                            (__frontier_6176_alt_6202, __frontier_6176_use_dense_6210, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_7a96e77fcd5d49f5ba1a827b04d1212e(__frontier_6176_alt_6202, __frontier_6176_use_dense_6210, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, _frontier_6176, finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1))
                        else
                            __frontier_6176_to_sparse_6211 = glam_release!(__frontier_6176_to_sparse_6211, glam_args)
                        end
                    else
                        __frontier_6176_in_dense_6205 = glam_release!(__frontier_6176_in_dense_6205, glam_args)
                        _frontier_6176 = glam_release!(_frontier_6176, glam_args)
                        _frontier_6176 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_6186, 0), finch_size(G, 1), ))
                        (__frontier_6176_alt_6202, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_f277461e6d4f4bd6915389a3b1e7b602(_frontier_alt_6186, G, visited, __frontier_6176_alt_6202, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, frontier, level, level_idx, _frontier_6176, finch_size(_frontier_alt_6186, 0), finch_size(_frontier_alt_6186, 1), finch_size(G, 1))
                        __frontier_6176_stored_6213 = glam_dimension_size(_frontier_6176, 1)
                        __frontier_6176_use_dense_6210 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6176_alt_6202, __frontier_6176_use_dense_6210, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_f0618131f2f447e39a5201010f8e230c(__frontier_6176_stored_6213, _frontier_6176, __frontier_6176_alt_6202, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_use_dense_6210)
                        __frontier_6176_stored_6213 = glam_release!(__frontier_6176_stored_6213, glam_args)
                        if __frontier_6176_use_dense_6210[]
                            __frontier_6176_alt_6202 = glam_release!(__frontier_6176_alt_6202, glam_args)
                            __frontier_6176_alt_6202 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1), ))
                            (__frontier_6176_alt_6202, __frontier_6176_use_dense_6210, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_06c80c3ce1494601a5e763842c18e846(_frontier_6176, __frontier_6176_use_dense_6210, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_alt_6202, finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1))
                        end
                    end
                    __frontier_6176_in_dense_6205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_0bf14c7e7007403ab0d7530bc1336f7f(__frontier_6176_use_dense_6210, __frontier_6176_alt_6202, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_in_dense_6205)
                    __frontier_6176_use_dense_6210 = glam_release!(__frontier_6176_use_dense_6210, glam_args)
                end
            else
                (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_94e1bf04b66e4b63b370d17cabbbe9e8(level, frontier, level_idx, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, visited, finch_size(frontier, 0), finch_size(frontier, 1))
                if _visited_in_dense_6197[]
                    _visited_in_dense_6197 = glam_release!(_visited_in_dense_6197, glam_args)
                    _visited_use_dense_6200 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_use_dense_6200, G, frontier, level, level_idx, visited, ) = kernel_2177c1baa383416680d8d547a9ad7a44(_visited_alt_6194, frontier, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, G, level, level_idx, visited, _visited_use_dense_6200, finch_size(frontier, 0), finch_size(frontier, 1))
                else
                    _visited_in_dense_6197 = glam_release!(_visited_in_dense_6197, glam_args)
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, G, frontier, level, level_idx, visited, ) = kernel_1760cbd610a649a78ce6e8b699e495a6(visited, frontier, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, G, level, level_idx, finch_size(frontier, 0), finch_size(frontier, 1))
                    _visited_stored_6201 = glam_dimension_size(visited, 1)
                    _visited_use_dense_6200 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_use_dense_6200, G, frontier, level, level_idx, visited, ) = kernel_e7cad56ddce8417097ad0e42df09d44b(_visited_stored_6201, visited, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, G, frontier, level, level_idx, _visited_use_dense_6200)
                    _visited_stored_6201 = glam_release!(_visited_stored_6201, glam_args)
                    if _visited_use_dense_6200[]
                        _visited_alt_6194 = glam_release!(_visited_alt_6194, glam_args)
                        _visited_alt_6194 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_use_dense_6200, G, frontier, level, level_idx, visited, ) = kernel_dd6a7a9c3db341c4a214f3bde568a0f7(visited, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_use_dense_6200, G, frontier, level, level_idx, _visited_alt_6194, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
                _visited_in_dense_6197 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, _visited_use_dense_6200, G, frontier, level, level_idx, visited, ) = kernel_0794623e5da8486f805be5170358b8cc(_visited_use_dense_6200, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, G, frontier, level, level_idx, visited, _visited_in_dense_6197)
                if _visited_use_dense_6200[]
                    _visited_use_dense_6200 = glam_release!(_visited_use_dense_6200, glam_args)
                    if __frontier_6176_in_dense_6205[]
                        __frontier_6176_in_dense_6205 = glam_release!(__frontier_6176_in_dense_6205, glam_args)
                        __frontier_6176_alt_6202 = glam_release!(__frontier_6176_alt_6202, glam_args)
                        __frontier_6176_alt_6202 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                        __frontier_6176_nnz_6216 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6176_use_dense_6214 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6176_to_sparse_6215 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6176_alt_6202, __frontier_6176_to_sparse_6215, __frontier_6176_use_dense_6214, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_28c016b273a34bf4a9bf7647cc3d7342(frontier, G, _visited_alt_6194, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_in_dense_6197, level, level_idx, visited, __frontier_6176_alt_6202, __frontier_6176_nnz_6216, __frontier_6176_use_dense_6214, __frontier_6176_to_sparse_6215, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1))
                        __frontier_6176_nnz_6216 = glam_release!(__frontier_6176_nnz_6216, glam_args)
                        if __frontier_6176_to_sparse_6215[]
                            __frontier_6176_to_sparse_6215 = glam_release!(__frontier_6176_to_sparse_6215, glam_args)
                            _frontier_6176 = glam_release!(_frontier_6176, glam_args)
                            _frontier_6176 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1), ))
                            (__frontier_6176_alt_6202, __frontier_6176_use_dense_6214, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_7a96e77fcd5d49f5ba1a827b04d1212e(__frontier_6176_alt_6202, __frontier_6176_use_dense_6214, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, _frontier_6176, finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1))
                        else
                            __frontier_6176_to_sparse_6215 = glam_release!(__frontier_6176_to_sparse_6215, glam_args)
                        end
                    else
                        __frontier_6176_in_dense_6205 = glam_release!(__frontier_6176_in_dense_6205, glam_args)
                        _frontier_6176 = glam_release!(_frontier_6176, glam_args)
                        _frontier_6176 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__frontier_6176_alt_6202, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_14ad42403f694a66af56c8d6b0c898d6(frontier, G, _visited_alt_6194, __frontier_6176_alt_6202, _frontier_alt_6186, _frontier_in_dense_6189, _visited_in_dense_6197, level, level_idx, visited, _frontier_6176, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_6176_stored_6217 = glam_dimension_size(_frontier_6176, 1)
                        __frontier_6176_use_dense_6214 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6176_alt_6202, __frontier_6176_use_dense_6214, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_f0618131f2f447e39a5201010f8e230c(__frontier_6176_stored_6217, _frontier_6176, __frontier_6176_alt_6202, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_use_dense_6214)
                        __frontier_6176_stored_6217 = glam_release!(__frontier_6176_stored_6217, glam_args)
                        if __frontier_6176_use_dense_6214[]
                            __frontier_6176_alt_6202 = glam_release!(__frontier_6176_alt_6202, glam_args)
                            __frontier_6176_alt_6202 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1), ))
                            (__frontier_6176_alt_6202, __frontier_6176_use_dense_6214, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_06c80c3ce1494601a5e763842c18e846(_frontier_6176, __frontier_6176_use_dense_6214, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_alt_6202, finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1))
                        end
                    end
                    __frontier_6176_in_dense_6205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_0bf14c7e7007403ab0d7530bc1336f7f(__frontier_6176_use_dense_6214, __frontier_6176_alt_6202, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_in_dense_6205)
                    __frontier_6176_use_dense_6214 = glam_release!(__frontier_6176_use_dense_6214, glam_args)
                else
                    _visited_use_dense_6200 = glam_release!(_visited_use_dense_6200, glam_args)
                    if __frontier_6176_in_dense_6205[]
                        __frontier_6176_in_dense_6205 = glam_release!(__frontier_6176_in_dense_6205, glam_args)
                        __frontier_6176_alt_6202 = glam_release!(__frontier_6176_alt_6202, glam_args)
                        __frontier_6176_alt_6202 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                        __frontier_6176_nnz_6220 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6176_use_dense_6218 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6176_to_sparse_6219 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6176_alt_6202, __frontier_6176_to_sparse_6219, __frontier_6176_use_dense_6218, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_035a4c57b8a54f9a8cd93e7d77678bf3(frontier, G, visited, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, level, level_idx, __frontier_6176_alt_6202, __frontier_6176_nnz_6220, __frontier_6176_use_dense_6218, __frontier_6176_to_sparse_6219, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1))
                        __frontier_6176_nnz_6220 = glam_release!(__frontier_6176_nnz_6220, glam_args)
                        if __frontier_6176_to_sparse_6219[]
                            __frontier_6176_to_sparse_6219 = glam_release!(__frontier_6176_to_sparse_6219, glam_args)
                            _frontier_6176 = glam_release!(_frontier_6176, glam_args)
                            _frontier_6176 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1), ))
                            (__frontier_6176_alt_6202, __frontier_6176_use_dense_6218, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_7a96e77fcd5d49f5ba1a827b04d1212e(__frontier_6176_alt_6202, __frontier_6176_use_dense_6218, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, _frontier_6176, finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1))
                        else
                            __frontier_6176_to_sparse_6219 = glam_release!(__frontier_6176_to_sparse_6219, glam_args)
                        end
                    else
                        __frontier_6176_in_dense_6205 = glam_release!(__frontier_6176_in_dense_6205, glam_args)
                        _frontier_6176 = glam_release!(_frontier_6176, glam_args)
                        _frontier_6176 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__frontier_6176_alt_6202, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_00ef274db78d4bfba2ab1076ad2ffdce(frontier, G, visited, __frontier_6176_alt_6202, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, level, level_idx, _frontier_6176, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_6176_stored_6221 = glam_dimension_size(_frontier_6176, 1)
                        __frontier_6176_use_dense_6218 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6176_alt_6202, __frontier_6176_use_dense_6218, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_f0618131f2f447e39a5201010f8e230c(__frontier_6176_stored_6221, _frontier_6176, __frontier_6176_alt_6202, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_use_dense_6218)
                        __frontier_6176_stored_6221 = glam_release!(__frontier_6176_stored_6221, glam_args)
                        if __frontier_6176_use_dense_6218[]
                            __frontier_6176_alt_6202 = glam_release!(__frontier_6176_alt_6202, glam_args)
                            __frontier_6176_alt_6202 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1), ))
                            (__frontier_6176_alt_6202, __frontier_6176_use_dense_6218, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_06c80c3ce1494601a5e763842c18e846(_frontier_6176, __frontier_6176_use_dense_6218, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_alt_6202, finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1))
                        end
                    end
                    __frontier_6176_in_dense_6205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_0bf14c7e7007403ab0d7530bc1336f7f(__frontier_6176_use_dense_6218, __frontier_6176_alt_6202, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, __frontier_6176_in_dense_6205)
                    __frontier_6176_use_dense_6218 = glam_release!(__frontier_6176_use_dense_6218, glam_args)
                end
            end
            if __frontier_6176_in_dense_6205[]
                if _frontier_in_dense_6189[]
                    _frontier_in_dense_6189 = glam_release!(_frontier_in_dense_6189, glam_args)
                    _frontier_alt_6186 = glam_release!(_frontier_alt_6186, glam_args)
                    _frontier_alt_6186 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1), ))
                    _frontier_nnz_6192 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_6190 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_6191 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_to_sparse_6191, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_10bae4b68e3b44f08de00b2acac0fd4c(__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, _frontier_alt_6186, _frontier_nnz_6192, _frontier_use_dense_6190, _frontier_to_sparse_6191, finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1))
                    _frontier_nnz_6192 = glam_release!(_frontier_nnz_6192, glam_args)
                    if _frontier_to_sparse_6191[]
                        _frontier_to_sparse_6191 = glam_release!(_frontier_to_sparse_6191, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1), ))
                        (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_9917682230cd45ebb7deddd836ccd505(__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, level, level_idx, visited, frontier, finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1))
                    else
                        _frontier_to_sparse_6191 = glam_release!(_frontier_to_sparse_6191, glam_args)
                    end
                else
                    _frontier_in_dense_6189 = glam_release!(_frontier_in_dense_6189, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1), ))
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_de1c9630ab6c4ec691afbae3a22c3294(__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _visited_alt_6194, _visited_in_dense_6197, G, level, level_idx, visited, frontier, finch_size(__frontier_6176_alt_6202, 0), finch_size(__frontier_6176_alt_6202, 1))
                    _frontier_stored_6193 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_6190 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_bd9ed5769de14d73879096799260fac0(_frontier_stored_6193, frontier, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _visited_alt_6194, _visited_in_dense_6197, G, level, level_idx, visited, _frontier_use_dense_6190)
                    _frontier_stored_6193 = glam_release!(_frontier_stored_6193, glam_args)
                    if _frontier_use_dense_6190[]
                        _frontier_alt_6186 = glam_release!(_frontier_alt_6186, glam_args)
                        _frontier_alt_6186 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(frontier, 1), ))
                        (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_9e7723f75f3b462192d05cdb986b97c9(frontier, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, level, level_idx, visited, _frontier_alt_6186, finch_size(frontier, 0), finch_size(frontier, 1))
                    end
                end
            else
                if _frontier_in_dense_6189[]
                    _frontier_in_dense_6189 = glam_release!(_frontier_in_dense_6189, glam_args)
                    _frontier_alt_6186 = glam_release!(_frontier_alt_6186, glam_args)
                    _frontier_alt_6186 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1), ))
                    _frontier_nnz_6192 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_6190 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_6191 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_to_sparse_6191, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_ce2c8870640d410cb169ea0d0d7a173a(_frontier_6176, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, _frontier_alt_6186, _frontier_nnz_6192, _frontier_use_dense_6190, _frontier_to_sparse_6191, finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1), finch_size(_frontier_alt_6186, 0), finch_size(_frontier_alt_6186, 1))
                    _frontier_nnz_6192 = glam_release!(_frontier_nnz_6192, glam_args)
                    if _frontier_to_sparse_6191[]
                        _frontier_to_sparse_6191 = glam_release!(_frontier_to_sparse_6191, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_6186, 0), finch_size(_frontier_alt_6186, 1), ))
                        (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_7a5c32cf372a4ff5b10a8d0292891437(_frontier_alt_6186, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, level, level_idx, visited, frontier, finch_size(_frontier_alt_6186, 0), finch_size(_frontier_alt_6186, 1))
                    else
                        _frontier_to_sparse_6191 = glam_release!(_frontier_to_sparse_6191, glam_args)
                    end
                else
                    _frontier_in_dense_6189 = glam_release!(_frontier_in_dense_6189, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1), ))
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_9e87d2f4db424185b8eddea29f151d3b(_frontier_6176, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_alt_6186, _visited_alt_6194, _visited_in_dense_6197, G, level, level_idx, visited, frontier, finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1))
                    _frontier_stored_6193 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_6190 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_bd9ed5769de14d73879096799260fac0(_frontier_stored_6193, frontier, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _visited_alt_6194, _visited_in_dense_6197, G, level, level_idx, visited, _frontier_use_dense_6190)
                    _frontier_stored_6193 = glam_release!(_frontier_stored_6193, glam_args)
                    if _frontier_use_dense_6190[]
                        _frontier_alt_6186 = glam_release!(_frontier_alt_6186, glam_args)
                        _frontier_alt_6186 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1), ))
                        (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_ccb1e6fe4f2f452f9f8be4b7cc73a882(_frontier_6176, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, _frontier_alt_6186, finch_size(_frontier_6176, 0), finch_size(_frontier_6176, 1))
                    end
                end
            end
            _frontier_in_dense_6189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _frontier_use_dense_6190, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, ) = kernel_e8a9142937b6447789874b8bf3e58d37(_frontier_use_dense_6190, level_idx, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, visited, _frontier_in_dense_6189)
            if _frontier_use_dense_6190[]
                _frontier_use_dense_6190 = glam_release!(_frontier_use_dense_6190, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, nonempty, visited, ) = kernel_272c93d17c10486db3f148299fcb46a7(_frontier_alt_6186, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_6186, 0), finch_size(_frontier_alt_6186, 1))
            else
                _frontier_use_dense_6190 = glam_release!(_frontier_use_dense_6190, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, frontier, level, level_idx, nonempty, visited, ) = kernel_3abe969bb2d04a1596dd3ab8da62f650(frontier, __frontier_6176_alt_6202, __frontier_6176_in_dense_6205, _frontier_6176, _frontier_alt_6186, _frontier_in_dense_6189, _visited_alt_6194, _visited_in_dense_6197, G, level, level_idx, visited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_6176_alt_6202 = glam_release!(__frontier_6176_alt_6202, glam_args)
    _frontier_6176 = glam_release!(_frontier_6176, glam_args)
    _frontier_alt_6186 = glam_release!(_frontier_alt_6186, glam_args)
    _visited_alt_6194 = glam_release!(_visited_alt_6194, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    visited = glam_release!(visited, glam_args)
    if _frontier_in_dense_6189[]
        _frontier_in_dense_6189 = glam_release!(_frontier_in_dense_6189, glam_args)
    else
        _frontier_in_dense_6189 = glam_release!(_frontier_in_dense_6189, glam_args)
    end
    if _visited_in_dense_6197[]
        _visited_in_dense_6197 = glam_release!(_visited_in_dense_6197, glam_args)
    else
        _visited_in_dense_6197 = glam_release!(_visited_in_dense_6197, glam_args)
    end
    if __frontier_6176_in_dense_6205[]
        __frontier_6176_in_dense_6205 = glam_release!(__frontier_6176_in_dense_6205, glam_args)
    else
        __frontier_6176_in_dense_6205 = glam_release!(__frontier_6176_in_dense_6205, glam_args)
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
