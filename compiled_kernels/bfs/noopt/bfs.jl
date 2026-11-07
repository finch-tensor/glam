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

# Out-degrees the GLAM backend computes outside of Finch kernels.

# The number of entries row i of the matrix A stores, for each row i, as a
# Dense Float64 vector with fill 0.0. A is Dense over its rows (Python axis
# 0), and its rows are the inner level. A sparse row level reads only its ptr
# vector, so this never walks the edges. It counts the stored entries, so it
# equals the sum of A over each row only when A stores no explicit fills.
function glam_outdegree(A)
    rows = A.lvl
    n = rows.shape
    deg = Vector{Float64}(undef, n)
    glam_row_lengths!(deg, rows.lvl)
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, deg), n))
end

glam_row_lengths!(deg, lvl::Finch.DenseLevel) = fill!(deg, lvl.shape)

function glam_row_lengths!(
    deg, lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel},
)
    ptr = lvl.ptr
    @inbounds for i in eachindex(deg)
        deg[i] = ptr[i + 1] - ptr[i]
    end
    return deg
end

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_6d6760c9a87546118e38a8a24088d9b6(v0,v1,v2)
        v2[] := finch_size(v0,0)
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
    Finch.@finch_kernel function kernel_4da6a7bf6b2c45768ebe5800577e1254(v0,v1,v2,v3)
        v0[identity(v1[] + 1)] := true
        v3[] := finch_size(v2,0)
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
    Finch.@finch_kernel function kernel_f00609b7f67c4f10abb05f9c93ebd3e1(v0,v1,v2,v3)
        v3[] := finch_size(v0,0)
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
    Finch.@finch_kernel function kernel_02f5ddc786154a8f831553537394f5c0(v0,v1,v2,v3,v4,v5,v6,v7)
        v4[] := 1
        v5 .= false
        for v12 = 1:v7
            v5[] |= v0[v12]
        end
        v6[] := finch_size(v0,0)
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
    Finch.@finch_kernel function kernel_126b6a0e67f94d109fb7c690e7880b66(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := finch_size(v0,0)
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
    Finch.@finch_kernel function kernel_05d836a71a4642229cb5fa7e67d6178e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := false
        v9[] := finch_size(v0,0)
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
    Finch.@finch_kernel function kernel_b3e471a942d04926b7e449c2e391ab24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := false
        v11[] := finch_size(v0,0)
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
    Finch.@finch_kernel function kernel_2203bf4a424a4b2c85d5e6fab749a405(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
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
    Finch.@finch_kernel function kernel_08f7a95907ba4050a4d6dc52bce419ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v21)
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
    Finch.@finch_kernel function kernel_f3db7eaf6ad64b1798eba94df58810e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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
    Finch.@finch_kernel function kernel_e439d6408a3548a9886e143f341637ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v21 = 1:v13
            v0[v21] |= v1[v21]
        end
        v11[] := true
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
    Finch.@finch_kernel function kernel_5044a6b552674c91b15de02b29a197fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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
    Finch.@finch_kernel function kernel_f02e45f442be4341932cdea31c07a05d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,0)))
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
    Finch.@finch_kernel function kernel_4f4b77d7751d4ad78f1f0c34c16bebed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_bec4b131b4034b7f9ec79b8d7dc5bb72(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_08a620ff96af4649851ce9605a04025f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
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
        v12[] := (v11[] > (0.1 * finch_size(v10,0)))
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
    Finch.@finch_kernel function kernel_359210496d4648e4bb37c9876ad6c2c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_9d5ed96dfac2474c852a7c77cbbf4b04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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
    Finch.@finch_kernel function kernel_9eaba7b04f1c40b18d3d6bd0f2b37b33(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,0)))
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
    Finch.@finch_kernel function kernel_bade81c6634448ad9f420405b96cde8e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_d447d47a984f4450b7507ab3fe281acb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_77d51aa4d89b4dfa859a85fea3da59c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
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
        v12[] := (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 22
# arguments: ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_359210496d4648e4bb37c9876ad6c2c1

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
    Finch.@finch_kernel function kernel_918fc139a2ad4691829aafaad78413d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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
# reuses kernel_9eaba7b04f1c40b18d3d6bd0f2b37b33

# block kernel 25
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#27, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_bade81c6634448ad9f420405b96cde8e

# block kernel 26
# arguments: ##frontier#0_use_dense#27 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_d447d47a984f4450b7507ab3fe281acb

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
    Finch.@finch_kernel function kernel_d883daa0201b418b8aaf73205e2d92d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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
    Finch.@finch_kernel function kernel_62cddb28dc6346878eb6980a9bf05640(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v21 = 1:v13
            v0[v21] |= v1[v21]
        end
        v11[] := true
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
    Finch.@finch_kernel function kernel_a807ee0020064b18925615b73f3b0237(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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
# reuses kernel_f02e45f442be4341932cdea31c07a05d

# block kernel 31
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_use_dense#18, G, frontier, level, level_idx, visited
# reuses kernel_4f4b77d7751d4ad78f1f0c34c16bebed

# block kernel 32
# arguments: #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, #visited_use_dense#18, G, frontier, level, level_idx, visited
# reuses kernel_bec4b131b4034b7f9ec79b8d7dc5bb72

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
    Finch.@finch_kernel function kernel_0b356f8ceed64ed1a72c044e065dd5fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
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
        v12[] := (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 34
# arguments: ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#31 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#31, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_359210496d4648e4bb37c9876ad6c2c1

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
    Finch.@finch_kernel function kernel_69194e9010ec4c96891551e7db133f32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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
# reuses kernel_9eaba7b04f1c40b18d3d6bd0f2b37b33

# block kernel 37
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#31 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#31, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_bade81c6634448ad9f420405b96cde8e

# block kernel 38
# arguments: ##frontier#0_use_dense#31 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_d447d47a984f4450b7507ab3fe281acb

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
    Finch.@finch_kernel function kernel_56f624534f634c2b8cf02d9ed702072d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v22)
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
        v12[] := (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 40
# arguments: ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#35 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#35, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_359210496d4648e4bb37c9876ad6c2c1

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
    Finch.@finch_kernel function kernel_a65d8883e2cf4424a352b9bafe3f2e7d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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
# reuses kernel_9eaba7b04f1c40b18d3d6bd0f2b37b33

# block kernel 43
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#35 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#20, ##frontier#0_use_dense#35, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_bade81c6634448ad9f420405b96cde8e

# block kernel 44
# arguments: ##frontier#0_use_dense#35 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#15 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#20, ##frontier#0_in_dense#22, #frontier#0, #frontier_alt#6, #frontier_in_dense#8, #visited_alt#13, #visited_in_dense#15, G, frontier, level, level_idx, visited
# reuses kernel_d447d47a984f4450b7507ab3fe281acb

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
    Finch.@finch_kernel function kernel_7104574eeace429288687cabe2ee340c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v10 .= false
        for v23 = 1:v14
            v10[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        v11 .= 0
        for v24 = 1:v14
            v11[] += !isequal(v0[v24],false)
        end
        v12[] := (v11[] > (0.1 * finch_size(v10,0)))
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
    Finch.@finch_kernel function kernel_47fc68aabbcc4c7083bc0e06850158ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_31b557a8b30244289c85477b5e6e0b5f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
    Finch.@finch_kernel function kernel_c9f6e4485d9b456c8a066caa3763d1bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,0)))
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
    Finch.@finch_kernel function kernel_627507a18afd4938bc699c41bdb8c586(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_a17823d7387940c087402ba0796f4bf5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v22)
        v10 .= false
        for v23 = 1:v14
            v10[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        v11 .= 0
        for v24 = 1:v22
            v11[] += !isequal(v10[v24],false)
        end
        v12[] := (v11[] > (0.1 * finch_size(v10,0)))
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
    Finch.@finch_kernel function kernel_d91610a5a9274efc8e1dfe5ab5c2e045(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_4271356899b9487497b0e7d0461a9aa4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# reuses kernel_c9f6e4485d9b456c8a066caa3763d1bf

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
    Finch.@finch_kernel function kernel_9441ebe829cf4b7492e38a5d72ef8649(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_ab4e19a809624c4c85358b9bbd0131a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_b9ddb1e1482140b99ad5593206a68ed0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_05f0992a9ca6444f85674ad98ba2b8ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v22 = 1:v13
            v12[] |= v0[v22]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v12,v11
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))

function bfs(G, source)
    local _init_arg_1, frontier, _init_arg_2, level, _init_arg_3, visited, level_idx, nonempty, _init_arg_4, _frontier_0, _init_arg_7, _frontier_alt_6, _frontier_in_dense_8, _init_arg_14, _visited_alt_13, _visited_in_dense_15, _init_arg_21, __frontier_0_alt_20, __frontier_0_in_dense_22, _visited_use_dense_16, _visited_stored_17, __frontier_0_nnz_25, __frontier_0_use_dense_23, __frontier_0_to_sparse_24, __frontier_0_stored_26, __frontier_0_nnz_29, __frontier_0_use_dense_27, __frontier_0_to_sparse_28, __frontier_0_stored_30, _visited_use_dense_18, _visited_stored_19, __frontier_0_nnz_33, __frontier_0_use_dense_31, __frontier_0_to_sparse_32, __frontier_0_stored_34, __frontier_0_nnz_37, __frontier_0_use_dense_35, __frontier_0_to_sparse_36, __frontier_0_stored_38, _frontier_nnz_11, _frontier_use_dense_9, _frontier_to_sparse_10, _frontier_stored_12
    glam_args = (G, source, )
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, G, source, ) = kernel_6d6760c9a87546118e38a8a24088d9b6(G, source, _init_arg_1)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1[]))), Int(_init_arg_1[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    _init_arg_2 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2, G, frontier, ) = kernel_4da6a7bf6b2c45768ebe5800577e1254(frontier, source, G, _init_arg_2)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_2[]))), Int(_init_arg_2[])))
    _init_arg_2 = glam_release!(_init_arg_2, glam_args)
    _init_arg_3 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_3, G, frontier, level, ) = kernel_f00609b7f67c4f10abb05f9c93ebd3e1(G, frontier, level, _init_arg_3)
    visited = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_3[]))), Int(_init_arg_3[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_3[])), Finch.PlusOneVector(Int64[])))
    _init_arg_3 = glam_release!(_init_arg_3, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4, G, frontier, level, level_idx, nonempty, visited, ) = kernel_02f5ddc786154a8f831553537394f5c0(frontier, G, level, visited, level_idx, nonempty, _init_arg_4, finch_size(frontier, 0))
    _frontier_0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_4[]))), Int(_init_arg_4[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_4[])), Finch.PlusOneVector(Int64[])))
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    _init_arg_7 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _init_arg_7, G, frontier, level, level_idx, nonempty, visited, ) = kernel_126b6a0e67f94d109fb7c690e7880b66(frontier, _frontier_0, G, level, level_idx, nonempty, visited, _init_arg_7)
    _frontier_alt_6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_7[]))), Int(_init_arg_7[])))
    _init_arg_7 = glam_release!(_init_arg_7, glam_args)
    _frontier_in_dense_8 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_14 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _frontier_alt_6, _frontier_in_dense_8, _init_arg_14, G, frontier, level, level_idx, nonempty, visited, ) = kernel_05d836a71a4642229cb5fa7e67d6178e(visited, _frontier_0, _frontier_alt_6, G, frontier, level, level_idx, nonempty, _frontier_in_dense_8, _init_arg_14)
    _visited_alt_13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_14[]))), Int(_init_arg_14[])))
    _init_arg_14 = glam_release!(_init_arg_14, glam_args)
    _visited_in_dense_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_21 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_6, _frontier_in_dense_8, _init_arg_21, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, ) = kernel_b3e471a942d04926b7e449c2e391ab24(_frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_15, _init_arg_21)
    _frontier_0 = glam_release!(_frontier_0, glam_args)
    __frontier_0_alt_20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_21[]))), Int(_init_arg_21[])))
    _init_arg_21 = glam_release!(_init_arg_21, glam_args)
    __frontier_0_in_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, ) = kernel_2203bf4a424a4b2c85d5e6fab749a405(__frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, __frontier_0_in_dense_22)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
        nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, ) = kernel_08f7a95907ba4050a4d6dc52bce419ca(level, frontier, level_idx, visited, G, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, _frontier_0, nonempty, finch_size(frontier, 0), finch_size(G, 1), finch_size(_frontier_0, 0))
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_8[]
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_f3db7eaf6ad64b1798eba94df58810e9(level, _frontier_alt_6, level_idx, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, visited, finch_size(_frontier_alt_6, 0))
                if _visited_in_dense_15[]
                    _visited_in_dense_15 = glam_release!(_visited_in_dense_15, glam_args)
                    _visited_use_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_16, G, frontier, level, level_idx, visited, ) = kernel_e439d6408a3548a9886e143f341637ed(_visited_alt_13, _frontier_alt_6, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_in_dense_8, G, frontier, level, level_idx, visited, _visited_use_dense_16, finch_size(_frontier_alt_6, 0))
                else
                    _visited_in_dense_15 = glam_release!(_visited_in_dense_15, glam_args)
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, visited, ) = kernel_5044a6b552674c91b15de02b29a197fb(visited, _frontier_alt_6, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, finch_size(_frontier_alt_6, 0))
                    _visited_stored_17 = glam_dimension_size(visited, 0)
                    _visited_use_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_16, G, frontier, level, level_idx, visited, ) = kernel_f02e45f442be4341932cdea31c07a05d(_visited_stored_17, visited, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, _visited_use_dense_16)
                    _visited_stored_17 = glam_release!(_visited_stored_17, glam_args)
                    if _visited_use_dense_16[]
                        _visited_alt_13 = glam_release!(_visited_alt_13, glam_args)
                        _visited_alt_13 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_16, G, frontier, level, level_idx, visited, ) = kernel_4f4b77d7751d4ad78f1f0c34c16bebed(visited, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_use_dense_16, G, frontier, level, level_idx, _visited_alt_13, finch_size(visited, 0))
                    end
                end
                _visited_in_dense_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, _visited_use_dense_16, G, frontier, level, level_idx, visited, ) = kernel_bec4b131b4034b7f9ec79b8d7dc5bb72(_visited_use_dense_16, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, visited, _visited_in_dense_15)
                if _visited_use_dense_16[]
                    _visited_use_dense_16 = glam_release!(_visited_use_dense_16, glam_args)
                    if __frontier_0_in_dense_22[]
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                        __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        __frontier_0_nnz_25 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_0_use_dense_23 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_0_to_sparse_24 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_to_sparse_24, __frontier_0_use_dense_23, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_08a620ff96af4649851ce9605a04025f(_frontier_alt_6, G, _visited_alt_13, _frontier_0, _frontier_in_dense_8, _visited_in_dense_15, frontier, level, level_idx, visited, __frontier_0_alt_20, __frontier_0_nnz_25, __frontier_0_use_dense_23, __frontier_0_to_sparse_24, finch_size(_frontier_alt_6, 0), finch_size(G, 1), finch_size(__frontier_0_alt_20, 0))
                        __frontier_0_nnz_25 = glam_release!(__frontier_0_nnz_25, glam_args)
                        if __frontier_0_to_sparse_24[]
                            __frontier_0_to_sparse_24 = glam_release!(__frontier_0_to_sparse_24, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_23, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_359210496d4648e4bb37c9876ad6c2c1(__frontier_0_alt_20, __frontier_0_use_dense_23, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_0, finch_size(__frontier_0_alt_20, 0))
                        else
                            __frontier_0_to_sparse_24 = glam_release!(__frontier_0_to_sparse_24, glam_args)
                        end
                    else
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_9d5ed96dfac2474c852a7c77cbbf4b04(_frontier_alt_6, G, _visited_alt_13, __frontier_0_alt_20, _frontier_in_dense_8, _visited_in_dense_15, frontier, level, level_idx, visited, _frontier_0, finch_size(_frontier_alt_6, 0), finch_size(G, 1))
                        __frontier_0_stored_26 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_23 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_use_dense_23, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_9eaba7b04f1c40b18d3d6bd0f2b37b33(__frontier_0_stored_26, _frontier_0, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_use_dense_23)
                        __frontier_0_stored_26 = glam_release!(__frontier_0_stored_26, glam_args)
                        if __frontier_0_use_dense_23[]
                            __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                            __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_23, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_bade81c6634448ad9f420405b96cde8e(_frontier_0, __frontier_0_use_dense_23, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_alt_20, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_d447d47a984f4450b7507ab3fe281acb(__frontier_0_use_dense_23, __frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_in_dense_22)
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
                        (__frontier_0_alt_20, __frontier_0_to_sparse_28, __frontier_0_use_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_77d51aa4d89b4dfa859a85fea3da59c8(_frontier_alt_6, G, visited, _frontier_0, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, frontier, level, level_idx, __frontier_0_alt_20, __frontier_0_nnz_29, __frontier_0_use_dense_27, __frontier_0_to_sparse_28, finch_size(_frontier_alt_6, 0), finch_size(G, 1), finch_size(__frontier_0_alt_20, 0))
                        __frontier_0_nnz_29 = glam_release!(__frontier_0_nnz_29, glam_args)
                        if __frontier_0_to_sparse_28[]
                            __frontier_0_to_sparse_28 = glam_release!(__frontier_0_to_sparse_28, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_359210496d4648e4bb37c9876ad6c2c1(__frontier_0_alt_20, __frontier_0_use_dense_27, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_0, finch_size(__frontier_0_alt_20, 0))
                        else
                            __frontier_0_to_sparse_28 = glam_release!(__frontier_0_to_sparse_28, glam_args)
                        end
                    else
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_918fc139a2ad4691829aafaad78413d6(_frontier_alt_6, G, visited, __frontier_0_alt_20, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, frontier, level, level_idx, _frontier_0, finch_size(_frontier_alt_6, 0), finch_size(G, 1))
                        __frontier_0_stored_30 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_27 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_use_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_9eaba7b04f1c40b18d3d6bd0f2b37b33(__frontier_0_stored_30, _frontier_0, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_use_dense_27)
                        __frontier_0_stored_30 = glam_release!(__frontier_0_stored_30, glam_args)
                        if __frontier_0_use_dense_27[]
                            __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                            __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_27, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_bade81c6634448ad9f420405b96cde8e(_frontier_0, __frontier_0_use_dense_27, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_alt_20, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_d447d47a984f4450b7507ab3fe281acb(__frontier_0_use_dense_27, __frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_in_dense_22)
                    __frontier_0_use_dense_27 = glam_release!(__frontier_0_use_dense_27, glam_args)
                end
            else
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_d883daa0201b418b8aaf73205e2d92d7(level, frontier, level_idx, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, visited, finch_size(frontier, 0))
                if _visited_in_dense_15[]
                    _visited_in_dense_15 = glam_release!(_visited_in_dense_15, glam_args)
                    _visited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_62cddb28dc6346878eb6980a9bf05640(_visited_alt_13, frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, G, level, level_idx, visited, _visited_use_dense_18, finch_size(frontier, 0))
                else
                    _visited_in_dense_15 = glam_release!(_visited_in_dense_15, glam_args)
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, visited, ) = kernel_a807ee0020064b18925615b73f3b0237(visited, frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, level, level_idx, finch_size(frontier, 0))
                    _visited_stored_19 = glam_dimension_size(visited, 0)
                    _visited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_f02e45f442be4341932cdea31c07a05d(_visited_stored_19, visited, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, _visited_use_dense_18)
                    _visited_stored_19 = glam_release!(_visited_stored_19, glam_args)
                    if _visited_use_dense_18[]
                        _visited_alt_13 = glam_release!(_visited_alt_13, glam_args)
                        _visited_alt_13 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_4f4b77d7751d4ad78f1f0c34c16bebed(visited, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_use_dense_18, G, frontier, level, level_idx, _visited_alt_13, finch_size(visited, 0))
                    end
                end
                _visited_in_dense_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_bec4b131b4034b7f9ec79b8d7dc5bb72(_visited_use_dense_18, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, G, frontier, level, level_idx, visited, _visited_in_dense_15)
                if _visited_use_dense_18[]
                    _visited_use_dense_18 = glam_release!(_visited_use_dense_18, glam_args)
                    if __frontier_0_in_dense_22[]
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                        __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        __frontier_0_nnz_33 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_0_use_dense_31 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_0_to_sparse_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_to_sparse_32, __frontier_0_use_dense_31, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_0b356f8ceed64ed1a72c044e065dd5fa(frontier, G, _visited_alt_13, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_in_dense_15, level, level_idx, visited, __frontier_0_alt_20, __frontier_0_nnz_33, __frontier_0_use_dense_31, __frontier_0_to_sparse_32, finch_size(frontier, 0), finch_size(G, 1), finch_size(__frontier_0_alt_20, 0))
                        __frontier_0_nnz_33 = glam_release!(__frontier_0_nnz_33, glam_args)
                        if __frontier_0_to_sparse_32[]
                            __frontier_0_to_sparse_32 = glam_release!(__frontier_0_to_sparse_32, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_31, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_359210496d4648e4bb37c9876ad6c2c1(__frontier_0_alt_20, __frontier_0_use_dense_31, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_0, finch_size(__frontier_0_alt_20, 0))
                        else
                            __frontier_0_to_sparse_32 = glam_release!(__frontier_0_to_sparse_32, glam_args)
                        end
                    else
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_69194e9010ec4c96891551e7db133f32(frontier, G, _visited_alt_13, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_in_dense_15, level, level_idx, visited, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_0_stored_34 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_31 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_use_dense_31, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_9eaba7b04f1c40b18d3d6bd0f2b37b33(__frontier_0_stored_34, _frontier_0, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_use_dense_31)
                        __frontier_0_stored_34 = glam_release!(__frontier_0_stored_34, glam_args)
                        if __frontier_0_use_dense_31[]
                            __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                            __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_31, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_bade81c6634448ad9f420405b96cde8e(_frontier_0, __frontier_0_use_dense_31, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_alt_20, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_d447d47a984f4450b7507ab3fe281acb(__frontier_0_use_dense_31, __frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_in_dense_22)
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
                        (__frontier_0_alt_20, __frontier_0_to_sparse_36, __frontier_0_use_dense_35, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_56f624534f634c2b8cf02d9ed702072d(frontier, G, visited, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, level, level_idx, __frontier_0_alt_20, __frontier_0_nnz_37, __frontier_0_use_dense_35, __frontier_0_to_sparse_36, finch_size(frontier, 0), finch_size(G, 1), finch_size(__frontier_0_alt_20, 0))
                        __frontier_0_nnz_37 = glam_release!(__frontier_0_nnz_37, glam_args)
                        if __frontier_0_to_sparse_36[]
                            __frontier_0_to_sparse_36 = glam_release!(__frontier_0_to_sparse_36, glam_args)
                            _frontier_0 = glam_release!(_frontier_0, glam_args)
                            _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_35, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_359210496d4648e4bb37c9876ad6c2c1(__frontier_0_alt_20, __frontier_0_use_dense_35, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_0, finch_size(__frontier_0_alt_20, 0))
                        else
                            __frontier_0_to_sparse_36 = glam_release!(__frontier_0_to_sparse_36, glam_args)
                        end
                    else
                        __frontier_0_in_dense_22 = glam_release!(__frontier_0_in_dense_22, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_a65d8883e2cf4424a352b9bafe3f2e7d(frontier, G, visited, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, level, level_idx, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_0_stored_38 = glam_dimension_size(_frontier_0, 0)
                        __frontier_0_use_dense_35 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__frontier_0_alt_20, __frontier_0_use_dense_35, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_9eaba7b04f1c40b18d3d6bd0f2b37b33(__frontier_0_stored_38, _frontier_0, __frontier_0_alt_20, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_use_dense_35)
                        __frontier_0_stored_38 = glam_release!(__frontier_0_stored_38, glam_args)
                        if __frontier_0_use_dense_35[]
                            __frontier_0_alt_20 = glam_release!(__frontier_0_alt_20, glam_args)
                            __frontier_0_alt_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                            (__frontier_0_alt_20, __frontier_0_use_dense_35, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_bade81c6634448ad9f420405b96cde8e(_frontier_0, __frontier_0_use_dense_35, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_alt_20, finch_size(_frontier_0, 0))
                        end
                    end
                    __frontier_0_in_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_d447d47a984f4450b7507ab3fe281acb(__frontier_0_use_dense_35, __frontier_0_alt_20, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, __frontier_0_in_dense_22)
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
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_to_sparse_10, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_7104574eeace429288687cabe2ee340c(__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_alt_6, _frontier_nnz_11, _frontier_use_dense_9, _frontier_to_sparse_10, finch_size(__frontier_0_alt_20, 0))
                    _frontier_nnz_11 = glam_release!(_frontier_nnz_11, glam_args)
                    if _frontier_to_sparse_10[]
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_47fc68aabbcc4c7083bc0e06850158ef(__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, frontier, finch_size(__frontier_0_alt_20, 0))
                    else
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                    end
                else
                    _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_0_alt_20, 0), ))
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_31b557a8b30244289c85477b5e6e0b5f(__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, frontier, finch_size(__frontier_0_alt_20, 0))
                    _frontier_stored_12 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_9 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_c9f6e4485d9b456c8a066caa3763d1bf(_frontier_stored_12, frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, _frontier_use_dense_9)
                    _frontier_stored_12 = glam_release!(_frontier_stored_12, glam_args)
                    if _frontier_use_dense_9[]
                        _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
                        _frontier_alt_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_627507a18afd4938bc699c41bdb8c586(frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, _frontier_alt_6, finch_size(frontier, 0))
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
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_to_sparse_10, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_a17823d7387940c087402ba0796f4bf5(_frontier_0, __frontier_0_alt_20, __frontier_0_in_dense_22, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_alt_6, _frontier_nnz_11, _frontier_use_dense_9, _frontier_to_sparse_10, finch_size(_frontier_0, 0), finch_size(_frontier_alt_6, 0))
                    _frontier_nnz_11 = glam_release!(_frontier_nnz_11, glam_args)
                    if _frontier_to_sparse_10[]
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_alt_6, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_d91610a5a9274efc8e1dfe5ab5c2e045(_frontier_alt_6, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, frontier, finch_size(_frontier_alt_6, 0))
                    else
                        _frontier_to_sparse_10 = glam_release!(_frontier_to_sparse_10, glam_args)
                    end
                else
                    _frontier_in_dense_8 = glam_release!(_frontier_in_dense_8, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_0, 0), ))
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_4271356899b9487497b0e7d0461a9aa4(_frontier_0, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, frontier, finch_size(_frontier_0, 0))
                    _frontier_stored_12 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_9 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_c9f6e4485d9b456c8a066caa3763d1bf(_frontier_stored_12, frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, _frontier_use_dense_9)
                    _frontier_stored_12 = glam_release!(_frontier_stored_12, glam_args)
                    if _frontier_use_dense_9[]
                        _frontier_alt_6 = glam_release!(_frontier_alt_6, glam_args)
                        _frontier_alt_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                        (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_9441ebe829cf4b7492e38a5d72ef8649(_frontier_0, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, _frontier_alt_6, finch_size(_frontier_0, 0))
                    end
                end
            end
            _frontier_in_dense_8 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _frontier_use_dense_9, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, ) = kernel_ab4e19a809624c4c85358b9bbd0131a9(_frontier_use_dense_9, level_idx, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _visited_alt_13, _visited_in_dense_15, G, frontier, level, visited, _frontier_in_dense_8)
            if _frontier_use_dense_9[]
                _frontier_use_dense_9 = glam_release!(_frontier_use_dense_9, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, ) = kernel_b9ddb1e1482140b99ad5593206a68ed0(_frontier_alt_6, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_6, 0))
            else
                _frontier_use_dense_9 = glam_release!(_frontier_use_dense_9, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, frontier, level, level_idx, nonempty, visited, ) = kernel_05f0992a9ca6444f85674ad98ba2b8ad(frontier, __frontier_0_alt_20, __frontier_0_in_dense_22, _frontier_0, _frontier_alt_6, _frontier_in_dense_8, _visited_alt_13, _visited_in_dense_15, G, level, level_idx, visited, nonempty, finch_size(frontier, 0))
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
