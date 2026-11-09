module Glam_bfs

using Finch

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

# The value of the 0-d tensor t, which a kernel takes as a Finch.Scalar.
function glam_scalar_value(t)
    val = t.lvl.val
    return isempty(val) ? Finch.fill_value(t) : val[1]
end

# Store the value of the Finch.Scalar s, which a kernel ran on, in the 0-d
# tensor t it stands for.
function glam_scalar_store!(t, s)
    val = t.lvl.val
    isempty(val) ? push!(val, s.val) : (val[1] = s.val)
    return t
end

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

function glam_child_positions(lvl::Union{Finch.SparseListLevel, Finch.SparseHashLevel})
    ptr = lvl.ptr
    return (ptr[end] - ptr[1]) / (length(ptr) - 1)
end

# A byte map sets ptr only at the bounds of the parents it stores under, so an
# empty last parent leaves ptr[end] at 0. srt holds exactly the positions it
# stores once frozen.
function glam_child_positions(lvl::Finch.SparseByteMapLevel)
    return length(lvl.srt) / (length(lvl.ptr) - 1)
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

# The entries of a tensor which are not fill, which the GLAM kernels writing
# a registered dense tensor count.

# The positions level `level` of A holds per position of the level above it,
# 0-based and the innermost level by default, as a Float64 scalar with fill
# 0.0, where count holds the entries of A which are not fill. The innermost
# level holds those entries, spread over the positions of the levels above
# it, and every other level holds the positions it stores.
function glam_nnz(A, count, level = ndims(A) - 1)
    level < ndims(A) - 1 && return glam_dimension_size(A, level)
    # The levels above the innermost are the Julia axes after the first.
    outer = prod(size(A)[2:end]; init = 1)
    return Finch.Tensor(Finch.ElementLevel(0.0, Float64[count[] / outer]))
end

# The entries of A which are not its fill, as an Int64 scalar with fill 0.
function glam_count_nnz(A)
    fill = Finch.fill_value(A)
    n = count(x -> !isequal(x, fill), A)
    return Finch.Tensor(Finch.ElementLevel(0, Int64[n]))
end

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_6d7eb44978f94d1384cdcf82372639e0_scalars(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

function kernel_6d7eb44978f94d1384cdcf82372639e0(v0, v1, v2)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_6d7eb44978f94d1384cdcf82372639e0_scalars(v0, glam_s_v1, glam_s_v2)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#2 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_9514861d30a34c9292391d6b10b99bda_scalars(v0,v1,v2,v3)
        v0[identity(v1[] + 1)] := true
        v3[] := finch_size(v2,0)
        return v3,v2,v0
    end
end)

function kernel_9514861d30a34c9292391d6b10b99bda(v0, v1, v2, v3)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_9514861d30a34c9292391d6b10b99bda_scalars(v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#3 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#3, G, frontier, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_33bc6ad214b443ed89c22f2fbb8aa84f_scalars(v0,v1,v2,v3)
        v3[] := finch_size(v0,0)
        return v3,v0,v1,v2
    end
end)

function kernel_33bc6ad214b443ed89c22f2fbb8aa84f(v0, v1, v2, v3)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_33bc6ad214b443ed89c22f2fbb8aa84f_scalars(v0, v1, v2, glam_s_v3)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 3
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#20 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#4, G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#20
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
    Finch.@finch_kernel function kernel_bc250d222f3e4b1c8263efaa480c9f3e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= 0
        for v13 = 1:v8
            v0[v13] := true
            v7[] += !isequal(true,false)
        end
        v4[] := 1
        v5[] := true
        v6[] := finch_size(v1,0)
        return v6,v2,v1,v3,v4,v5,v0,v7
    end
end)

function kernel_bc250d222f3e4b1c8263efaa480c9f3e(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_bc250d222f3e4b1c8263efaa480c9f3e_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #init_arg#9 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#0, #init_arg#9, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_515defecb44a4f539e864e12bcae4636_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := finch_size(v0,0)
        return v1,v7,v2,v0,v3,v4,v5,v6
    end
end)

function kernel_515defecb44a4f539e864e12bcae4636(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_515defecb44a4f539e864e12bcae4636_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 5
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#18 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #init_arg#18, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_d5bb13215a944a9f9d9a4438bbe05551_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := false
        v9[] := finch_size(v0,0)
        return v1,v2,v8,v9,v3,v4,v5,v6,v7,v0
    end
end)

function kernel_d5bb13215a944a9f9d9a4438bbe05551(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_d5bb13215a944a9f9d9a4438bbe05551_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 6
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#41 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #init_arg#41, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_7778d98cb3b8495eb180ead98c1407c8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := true
        v11[] := finch_size(v0,0)
        return v0,v1,v2,v11,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_7778d98cb3b8495eb180ead98c1407c8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_7778d98cb3b8495eb180ead98c1407c8_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b3b1a065d484450bb72480b400751593_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_b3b1a065d484450bb72480b400751593(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_b3b1a065d484450bb72480b400751593_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 8
# arguments: #unvisited_stored#22 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#23 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#21 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#21, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_184be05c71594d899957882cf8055047_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(min(v0[],max(finch_size(v1,0),1)),finch_size(v2,0))
        v15[] := (v14[] > (0.04 * finch_size(v2,0)))
        return v3,v4,v5,v6,v7,v8,v1,v9,v15,v10,v11,v12,v13,v2
    end
end)

function kernel_184be05c71594d899957882cf8055047(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_184be05c71594d899957882cf8055047_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#20 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#322 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#20
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_97d41545ea74453b8118f7a34ea5df99_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v24 = 1:v15
            let v25 = v1[v24]
                v0[v24] |= (v25 * v2[])
                v14[] += Finch.and(v3[v24],v25)
            end
        end
        v13[] += -(v14[])
        for v26 = 1:v15
            v3[v26] &= !(v1[v26])
        end
        return v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v0,v2,v3,v13
    end
end)

function kernel_97d41545ea74453b8118f7a34ea5df99(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_97d41545ea74453b8118f7a34ea5df99_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: #unvisited_stored#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#21 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#25 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_to_sparse#25, #unvisited_use_dense#21, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3290f69eb83349338a1e6289d0191fd1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := (v0[] > (0.04 * finch_size(v1,0)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v15,v14,v10,v11,v12,v13,v1
    end
end)

function kernel_3290f69eb83349338a1e6289d0191fd1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_3290f69eb83349338a1e6289d0191fd1_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#21 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#21, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_6fe5f38ef06344b6aaa8e023fa88b921_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v23 = 1:v14
            let v24 = v0[v23]
                if !isequal(v24,false)
                    v13[v23] <<Finch.initwrite(false)>>= v24
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v13,v8,v9,v10,v11,v12,v0
    end
end)

function kernel_6fe5f38ef06344b6aaa8e023fa88b921(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_6fe5f38ef06344b6aaa8e023fa88b921_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 12
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#21 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#21, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_b8ccfa12c42240f0a610475a3bd47bad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v23 = 1:v14
            let v24 = v3[v23]
                let v25 = v1[v23]
                    v0[v23] |= (v25 * v2[])
                    if !isequal(Finch.and(v24,!(v25)),false)
                        v13[v23] <<Finch.initwrite(false)>>= Finch.and(v24,!(v25))
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v1,v13,v10,v11,v12,v0,v2,v3
    end
end)

function kernel_b8ccfa12c42240f0a610475a3bd47bad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_b8ccfa12c42240f0a610475a3bd47bad_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 13
# arguments: ##unvisited_alt#17_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#21 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#21, G, frontier, level, level_idx, unvisited
# reuses kernel_184be05c71594d899957882cf8055047

# block kernel 14
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#20 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#20
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_5da4a6cdcece4d42a8e1fff2939a83cf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        v13 .= 0
        for v23 = 1:v14
            let v24 = v3[v23]
                let v25 = v1[v23]
                    v0[v23] |= (v25 * v2[])
                    v12[v23] <<Finch.initwrite(false)>>= Finch.and(v24,!(v25))
                    v13[] += !isequal(Finch.and(v24,!(v25)),false)
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v1,v3,v10,v11,v0,v2,v12,v13
    end
end)

function kernel_5da4a6cdcece4d42a8e1fff2939a83cf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_5da4a6cdcece4d42a8e1fff2939a83cf_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 15
# arguments: #unvisited_stored#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#21 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_to_sparse#29, #unvisited_use_dense#21, G, frontier, level, level_idx, unvisited
# reuses kernel_3290f69eb83349338a1e6289d0191fd1

# block kernel 16
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#21 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#21, G, frontier, level, level_idx, unvisited
# reuses kernel_6fe5f38ef06344b6aaa8e023fa88b921

# block kernel 17
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#21 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#21, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_fac6f5fb2d3c4f89aedccff921a8c43b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v14
            let v24 = v1[v23]
                v0[v23] |= (v24 * v2[])
                v3[v23] &= !(v24)
            end
        end
        return v4,v5,v6,v7,v8,v9,v1,v3,v10,v11,v12,v0,v2,v13
    end
end)

function kernel_fac6f5fb2d3c4f89aedccff921a8c43b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_fac6f5fb2d3c4f89aedccff921a8c43b_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 18
# arguments: #unvisited_use_dense#21 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, #unvisited_use_dense#21, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3f0d8b4a15f14a9d838d59008f6e0109_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v14,v0,v9,v10,v11,v12,v13
    end
end)

function kernel_3f0d8b4a15f14a9d838d59008f6e0109(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_3f0d8b4a15f14a9d838d59008f6e0109_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#46 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#44 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#44, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_41522f6ab564493994fa079a9190ec1b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v16[] := (v15[] > (0.04 * finch_size(v4,0)))
        return v4,v16,v2,v5,v6,v7,v8,v0,v9,v10,v1,v11,v12,v13,v14
    end
end)

function kernel_41522f6ab564493994fa079a9190ec1b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_41522f6ab564493994fa079a9190ec1b_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 20
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#40_nnz_count#43 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#40_nnz_count#43
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_0104335dc4f2472bb175ff875e40b044_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        v13[v26] |= Finch.and(Finch.and(v25,v1[v26,v24]),v2[v26])
                    end
                end
            end
        end
        v14 .= 0
        for v27 = 1:v17
            v14[] += !isequal(v13[v27],false)
        end
        return v13,v3,v4,v5,v6,v7,v0,v8,v9,v1,v10,v11,v12,v2,v14
    end
end)

function kernel_0104335dc4f2472bb175ff875e40b044(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_0104335dc4f2472bb175ff875e40b044_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, v13, glam_s_v14, v15, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 21
# arguments: ###frontier#0_alt#40_stored#48 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#44 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#49 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_to_sparse#49, ##frontier#0_use_dense#44, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8c7758d3a06947159ab6fd84c8452314_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := (v0[] > (0.04 * finch_size(v1,0)))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v1,v16,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_8c7758d3a06947159ab6fd84c8452314(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_8c7758d3a06947159ab6fd84c8452314_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 22
# arguments: ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#44 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#44, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_c3ae0bdacf0740e1b0947b9cb1647149_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    v14[v24] <<Finch.initwrite(false)>>= v25
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_c3ae0bdacf0740e1b0947b9cb1647149(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_c3ae0bdacf0740e1b0947b9cb1647149_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 23
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#44 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#44, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_68b2f582648144df9cff5de03e4b99d9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        let v27 = v2[v26]
                            let v28 = v1[v26,v24]
                                if !isequal(Finch.and(Finch.and(v25,v28),v27),false)
                                    v14[v26] |= Finch.and(Finch.and(v25,v28),v27)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v14,v0,v9,v10,v1,v11,v12,v13,v2
    end
end)

function kernel_68b2f582648144df9cff5de03e4b99d9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_68b2f582648144df9cff5de03e4b99d9_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15, v17)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 24
# arguments: ##frontier#0_use_dense#44 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_017460ac8ace4e8d84c39e6b2ebeced5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_017460ac8ace4e8d84c39e6b2ebeced5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_017460ac8ace4e8d84c39e6b2ebeced5_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 25
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#17_stored#52 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#53 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#50 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#50, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4f3d7bf527a749bc9a884afbf69ba048_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v16[] := (v15[] > (0.04 * finch_size(v4,0)))
        return v4,v16,v5,v2,v6,v7,v8,v0,v9,v10,v1,v11,v12,v13,v14
    end
end)

function kernel_4f3d7bf527a749bc9a884afbf69ba048(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_4f3d7bf527a749bc9a884afbf69ba048_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 26
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#40_nnz_count#43 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#40_nnz_count#43
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_c451522fdcf744f29f883406d7a76d3f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        v13[v26] |= Finch.and(Finch.and(v25,v1[v26,v24]),v2[Finch.follow(v26)])
                    end
                end
            end
        end
        v14 .= 0
        for v27 = 1:v17
            v14[] += !isequal(v13[v27],false)
        end
        return v13,v3,v4,v5,v6,v7,v0,v2,v8,v1,v9,v10,v11,v12,v14
    end
end)

function kernel_c451522fdcf744f29f883406d7a76d3f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_c451522fdcf744f29f883406d7a76d3f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 27
# arguments: ###frontier#0_alt#40_stored#54 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#50 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#55 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_to_sparse#55, ##frontier#0_use_dense#50, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_8c7758d3a06947159ab6fd84c8452314

# block kernel 28
# arguments: ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#50 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#50, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_c3ae0bdacf0740e1b0947b9cb1647149

# block kernel 29
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#50 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#50, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_b176a322c4e54752a27ac2aa95543b06_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        let v27 = v2[Finch.follow(v26)]
                            let v28 = v1[v26,v24]
                                if !isequal(Finch.and(Finch.and(v25,v28),v27),false)
                                    v14[v26] |= Finch.and(Finch.and(v25,v28),v27)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v14,v0,v2,v9,v1,v10,v11,v12,v13
    end
end)

function kernel_b176a322c4e54752a27ac2aa95543b06(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_b176a322c4e54752a27ac2aa95543b06_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v15, v17)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 30
# arguments: ##frontier#0_use_dense#50 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_017460ac8ace4e8d84c39e6b2ebeced5

# block kernel 31
# arguments: #unvisited_stored#31 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#30, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_27a76849760b4558a4892801f38262ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(min(v0[],max((finch_size(v1,0) - v2[]),1)),finch_size(v3,0))
        v16[] := (v15[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v6,v7,v8,v9,v10,v11,v16,v12,v1,v13,v14,v3
    end
end)

function kernel_27a76849760b4558a4892801f38262ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_27a76849760b4558a4892801f38262ce_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 32
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#20 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#1263 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#20
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_8f92d462b90f4a629549855398012fe7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v24 = 1:v15
            let v25 = v1[v24]
                v0[v24] |= (v25 * v2[])
                v14[] += Finch.and(v3[v24],v25)
            end
        end
        v13[] += -(v14[])
        for v26 = 1:v15
            v3[v26] &= !(v1[v26])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v0,v2,v3,v13
    end
end)

function kernel_8f92d462b90f4a629549855398012fe7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_8f92d462b90f4a629549855398012fe7_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 33
# arguments: #unvisited_stored#33 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#34 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_to_sparse#34, #unvisited_use_dense#30, G, frontier, level, level_idx, unvisited
# reuses kernel_3290f69eb83349338a1e6289d0191fd1

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#30, G, frontier, level, level_idx, unvisited
# reuses kernel_6fe5f38ef06344b6aaa8e023fa88b921

# block kernel 35
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#30, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_2c83a66b207f4bb3b27e92cd41f401ca_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v23 = 1:v14
            let v24 = v3[v23]
                let v25 = v1[v23]
                    v0[v23] |= (v25 * v2[])
                    if !isequal(Finch.and(v24,!(v25)),false)
                        v13[v23] <<Finch.initwrite(false)>>= Finch.and(v24,!(v25))
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v13,v11,v12,v1,v0,v2,v3
    end
end)

function kernel_2c83a66b207f4bb3b27e92cd41f401ca(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_2c83a66b207f4bb3b27e92cd41f401ca_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 36
# arguments: ##unvisited_alt#17_stored#35 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#36 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#30, G, frontier, level, level_idx, unvisited
# reuses kernel_27a76849760b4558a4892801f38262ce

# block kernel 37
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#20 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#20
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_56a058376aea47c384c0d4c95ea15423_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        v13 .= 0
        for v23 = 1:v14
            let v24 = v3[v23]
                let v25 = v1[v23]
                    v0[v23] |= (v25 * v2[])
                    v12[v23] <<Finch.initwrite(false)>>= Finch.and(v24,!(v25))
                    v13[] += !isequal(Finch.and(v24,!(v25)),false)
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v3,v11,v1,v0,v2,v12,v13
    end
end)

function kernel_56a058376aea47c384c0d4c95ea15423(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_56a058376aea47c384c0d4c95ea15423_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 38
# arguments: #unvisited_stored#37 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#38 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_to_sparse#38, #unvisited_use_dense#30, G, frontier, level, level_idx, unvisited
# reuses kernel_3290f69eb83349338a1e6289d0191fd1

# block kernel 39
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#30, G, frontier, level, level_idx, unvisited
# reuses kernel_6fe5f38ef06344b6aaa8e023fa88b921

# block kernel 40
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_use_dense#30, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_a201e7490bb84df8828160b0acf321d9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v14
            let v24 = v1[v23]
                v0[v23] |= (v24 * v2[])
                v3[v23] &= !(v24)
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v3,v11,v12,v1,v0,v2,v13
    end
end)

function kernel_a201e7490bb84df8828160b0acf321d9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_a201e7490bb84df8828160b0acf321d9_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 41
# arguments: #unvisited_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, #unvisited_use_dense#30, G, frontier, level, level_idx, unvisited
# reuses kernel_3f0d8b4a15f14a9d838d59008f6e0109

# block kernel 42
# arguments: #frontier_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#59 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#60 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#56 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#56, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_91fcec302d6d47128d19efe0c7548c05_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v17[] := (v16[] > (0.04 * finch_size(v4,0)))
        return v4,v17,v5,v6,v2,v7,v8,v9,v10,v11,v1,v12,v13,v14,v15
    end
end)

function kernel_91fcec302d6d47128d19efe0c7548c05(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_91fcec302d6d47128d19efe0c7548c05_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 43
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#40_nnz_count#43 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#40_nnz_count#43
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_9e084686478542809cf0497e04c219c0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        v13[v26] |= Finch.and(Finch.and(v25,v1[v26,v24]),v2[v26])
                    end
                end
            end
        end
        v14 .= 0
        for v27 = 1:v17
            v14[] += !isequal(v13[v27],false)
        end
        return v13,v3,v4,v5,v6,v7,v8,v9,v10,v1,v0,v11,v12,v2,v14
    end
end)

function kernel_9e084686478542809cf0497e04c219c0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_9e084686478542809cf0497e04c219c0_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, glam_s_v14, v15, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 44
# arguments: ###frontier#0_alt#40_stored#61 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#56 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#62 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_to_sparse#62, ##frontier#0_use_dense#56, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_8c7758d3a06947159ab6fd84c8452314

# block kernel 45
# arguments: ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#56 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#56, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_c3ae0bdacf0740e1b0947b9cb1647149

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#56 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#56, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_de9f9e0d05b3462fad5d159925a6b214_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        let v27 = v2[v26]
                            let v28 = v1[v26,v24]
                                if !isequal(Finch.and(Finch.and(v25,v28),v27),false)
                                    v14[v26] |= Finch.and(Finch.and(v25,v28),v27)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v14,v9,v10,v11,v1,v0,v12,v13,v2
    end
end)

function kernel_de9f9e0d05b3462fad5d159925a6b214(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_de9f9e0d05b3462fad5d159925a6b214_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14, v15, v17)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 47
# arguments: ##frontier#0_use_dense#56 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_017460ac8ace4e8d84c39e6b2ebeced5

# block kernel 48
# arguments: #frontier_stored#64 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#17_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#63 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#63, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_610526e46f404e52b57c34e2a198fbf5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v17[] := (v16[] > (0.04 * finch_size(v4,0)))
        return v4,v17,v5,v6,v7,v2,v8,v9,v10,v11,v1,v12,v13,v14,v15
    end
end)

function kernel_610526e46f404e52b57c34e2a198fbf5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_610526e46f404e52b57c34e2a198fbf5_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#40_nnz_count#43 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#40, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#40_nnz_count#43
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_a2b592180f424f0fb8b638da6c629ca2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        v13[v26] |= Finch.and(Finch.and(v25,v1[v26,v24]),v2[Finch.follow(v26)])
                    end
                end
            end
        end
        v14 .= 0
        for v27 = 1:v17
            v14[] += !isequal(v13[v27],false)
        end
        return v13,v3,v4,v5,v6,v7,v8,v2,v9,v1,v0,v10,v11,v12,v14
    end
end)

function kernel_a2b592180f424f0fb8b638da6c629ca2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_a2b592180f424f0fb8b638da6c629ca2_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 50
# arguments: ###frontier#0_alt#40_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#63 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#69 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_to_sparse#69, ##frontier#0_use_dense#63, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_8c7758d3a06947159ab6fd84c8452314

# block kernel 51
# arguments: ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#63 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#63, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_c3ae0bdacf0740e1b0947b9cb1647149

# block kernel 52
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#63 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_use_dense#63, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_1e9002e47c41421db3557522b8ff9e24_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        let v27 = v2[Finch.follow(v26)]
                            let v28 = v1[v26,v24]
                                if !isequal(Finch.and(Finch.and(v25,v28),v27),false)
                                    v14[v26] |= Finch.and(Finch.and(v25,v28),v27)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v14,v9,v2,v10,v1,v0,v11,v12,v13
    end
end)

function kernel_1e9002e47c41421db3557522b8ff9e24(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_1e9002e47c41421db3557522b8ff9e24_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14, v15, v17)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 53
# arguments: ##frontier#0_use_dense#63 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_017460ac8ace4e8d84c39e6b2ebeced5

# block kernel 54
# arguments: ##frontier#0_stored#13 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#14 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#12 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #frontier_use_dense#12, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e42afa1c0f6543f78eb2d3f1088f1fcd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(max(v0[],1),finch_size(v1,0))
        v17[] := (v16[] > (0.04 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v1,v17,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_e42afa1c0f6543f78eb2d3f1088f1fcd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_e42afa1c0f6543f78eb2d3f1088f1fcd_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 55
# arguments: ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#8_nnz_count#11 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited, ##frontier_alt#8_nnz_count#11
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
    Finch.@finch_kernel function kernel_2f15b7ba787c4d5093302517e7f12372_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        v15 .= 0
        for v25 = 1:v16
            let v26 = v0[v25]
                v14[v25] <<Finch.initwrite(false)>>= v26
                v15[] += !isequal(v26,false)
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v14,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_2f15b7ba787c4d5093302517e7f12372(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_2f15b7ba787c4d5093302517e7f12372_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, glam_s_v15, v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 56
# arguments: ##frontier_alt#8_stored#15 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#12 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #frontier_to_sparse#16, #frontier_use_dense#12, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fd3a50d6abb74cb3b16d622673149301_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * finch_size(v1,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v4,v5,v6,v7,v8,v1,v17,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_fd3a50d6abb74cb3b16d622673149301(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_fd3a50d6abb74cb3b16d622673149301_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 57
# arguments: ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#12 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #frontier_use_dense#12, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_1b12c3c90dc84063935274a88c4507e4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v25 = 1:v16
            let v26 = v0[v25]
                if !isequal(v26,false)
                    v15[v25] <<Finch.initwrite(false)>>= v26
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15,v12,v13,v14
    end
end)

function kernel_1b12c3c90dc84063935274a88c4507e4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_1b12c3c90dc84063935274a88c4507e4_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 58
# arguments: ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#12 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #frontier_use_dense#12, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_1b12c3c90dc84063935274a88c4507e4

# block kernel 59
# arguments: ##frontier#0_stored#13 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#14 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#12 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #frontier_use_dense#12, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_e42afa1c0f6543f78eb2d3f1088f1fcd

# block kernel 60
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#8_nnz_count#11 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited, ##frontier_alt#8_nnz_count#11
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
    Finch.@finch_kernel function kernel_303ca609e2d14cf28e60730b4610e9db_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        v15 .= 0
        for v25 = 1:v16
            let v26 = v0[v25]
                v14[v25] <<Finch.initwrite(false)>>= v26
                v15[] += !isequal(v26,false)
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v14,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_303ca609e2d14cf28e60730b4610e9db(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_303ca609e2d14cf28e60730b4610e9db_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, glam_s_v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 61
# arguments: ##frontier_alt#8_stored#15 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#12 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #frontier_to_sparse#16, #frontier_use_dense#12, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
# reuses kernel_fd3a50d6abb74cb3b16d622673149301

# block kernel 62
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#12 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #frontier_use_dense#12, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_a949761bf56e45afa4cd253e19374cab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v25 = 1:v16
            let v26 = v0[v25]
                if !isequal(v26,false)
                    v15[v25] <<Finch.initwrite(false)>>= v26
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v15,v12,v13,v14
    end
end)

function kernel_a949761bf56e45afa4cd253e19374cab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_a949761bf56e45afa4cd253e19374cab_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 63
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#12 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #frontier_use_dense#12, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_290579f013c240dcb656169041f39bb9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v25 = 1:v16
            let v26 = v0[v25]
                if !isequal(v26,false)
                    v15[v25] <<Finch.initwrite(false)>>= v26
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v15,v12,v13,v14
    end
end)

function kernel_290579f013c240dcb656169041f39bb9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_290579f013c240dcb656169041f39bb9_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 64
# arguments: #frontier_use_dense#12 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #frontier_use_dense#12, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_073daebb92764181b65627ec2763ac7a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v16,v0,v10,v11,v12,v13,v14,v1,v15
    end
end)

function kernel_073daebb92764181b65627ec2763ac7a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_073daebb92764181b65627ec2763ac7a_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 65
# arguments: ##frontier_alt#8_stored#71 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fd0cdc3687054731be7fb8ba92786d14_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v16
    end
end)

function kernel_fd0cdc3687054731be7fb8ba92786d14(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_fd0cdc3687054731be7fb8ba92786d14_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 66
# arguments: #frontier_stored#72 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#40, ##frontier#0_in_dense#42, #G_stored#45, #G_stored#51, #G_stored#58, #G_stored#65, #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #unvisited_alt#17, #unvisited_in_dense#19, G, frontier, level, level_idx, nonempty, unvisited
# reuses kernel_fd0cdc3687054731be7fb8ba92786d14

# block kernel 67
# arguments: #unvisited_in_dense#19 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_in_dense#42 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#39 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_in_dense#42, #unvisited_in_alt#39, level
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0399187747884b23928b54d6f54e3193_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_0399187747884b23928b54d6f54e3193(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_0399187747884b23928b54d6f54e3193_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function bfs(G, source)
    local _init_arg_1, frontier, _init_arg_2, level, _init_arg_3, unvisited, _unvisited_nnz_count_20, level_idx, nonempty, _init_arg_4, _frontier_0, _init_arg_9, _frontier_alt_8, __frontier_alt_8_nnz_count_11, _frontier_in_dense_10, _init_arg_18, _unvisited_alt_17, _unvisited_in_dense_19, _init_arg_41, __frontier_0_alt_40, ___frontier_0_alt_40_nnz_count_43, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _unvisited_stored_22, _unvisited_est_23, _unvisited_use_dense_21, _unvisited_nnz_delta_322, _unvisited_stored_24, _unvisited_to_sparse_25, __unvisited_alt_17_stored_26, _unvisited_est_27, _unvisited_stored_28, _unvisited_to_sparse_29, _unvisited_stored_46, __frontier_0_est_47, __frontier_0_use_dense_44, ___frontier_0_alt_40_stored_48, __frontier_0_to_sparse_49, __unvisited_alt_17_stored_52, __frontier_0_est_53, __frontier_0_use_dense_50, ___frontier_0_alt_40_stored_54, __frontier_0_to_sparse_55, _frontier_stored_70, _unvisited_stored_31, _unvisited_est_32, _unvisited_use_dense_30, _unvisited_nnz_delta_1263, _unvisited_stored_33, _unvisited_to_sparse_34, __unvisited_alt_17_stored_35, _unvisited_est_36, _unvisited_stored_37, _unvisited_to_sparse_38, _frontier_stored_57, _unvisited_stored_59, __frontier_0_est_60, __frontier_0_use_dense_56, ___frontier_0_alt_40_stored_61, __frontier_0_to_sparse_62, _frontier_stored_64, __unvisited_alt_17_stored_66, __frontier_0_est_67, __frontier_0_use_dense_63, ___frontier_0_alt_40_stored_68, __frontier_0_to_sparse_69, __frontier_0_stored_13, _frontier_est_14, _frontier_use_dense_12, __frontier_alt_8_stored_15, _frontier_to_sparse_16, __frontier_alt_8_stored_71, _frontier_stored_72, _unvisited_in_alt_39
    glam_args = (G, source, )
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, G, source, ) = kernel_6d7eb44978f94d1384cdcf82372639e0(G, source, _init_arg_1)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1[]))), Int(_init_arg_1[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    _init_arg_2 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2, G, frontier, ) = kernel_9514861d30a34c9292391d6b10b99bda(frontier, source, G, _init_arg_2)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_2[]))), Int(_init_arg_2[])))
    _init_arg_2 = glam_release!(_init_arg_2, glam_args)
    _init_arg_3 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_3, G, frontier, level, ) = kernel_33bc6ad214b443ed89c22f2fbb8aa84f(G, frontier, level, _init_arg_3)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_3[]))), Int(_init_arg_3[])))
    _init_arg_3 = glam_release!(_init_arg_3, glam_args)
    _unvisited_nnz_count_20 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_20 = glam_release!(_unvisited_nnz_count_20, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _unvisited_nnz_count_20 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_20, ) = kernel_bc250d222f3e4b1c8263efaa480c9f3e(unvisited, frontier, G, level, level_idx, nonempty, _init_arg_4, _unvisited_nnz_count_20, finch_size(unvisited, 0))
    _frontier_0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_4[]))), Int(_init_arg_4[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_4[])), Finch.PlusOneVector(Int64[])))
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    _init_arg_9 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _init_arg_9, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_515defecb44a4f539e864e12bcae4636(frontier, _frontier_0, G, level, level_idx, nonempty, unvisited, _init_arg_9)
    _frontier_alt_8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9[]))), Int(_init_arg_9[])))
    _init_arg_9 = glam_release!(_init_arg_9, glam_args)
    __frontier_alt_8_nnz_count_11 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_10 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_18 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _frontier_alt_8, _frontier_in_dense_10, _init_arg_18, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_d5bb13215a944a9f9d9a4438bbe05551(unvisited, _frontier_0, _frontier_alt_8, G, frontier, level, level_idx, nonempty, _frontier_in_dense_10, _init_arg_18)
    _unvisited_alt_17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_18[]))), Int(_init_arg_18[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_18[])), Finch.PlusOneVector(Int64[])))
    _init_arg_18 = glam_release!(_init_arg_18, glam_args)
    _unvisited_in_dense_19 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_41 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _frontier_alt_8, _frontier_in_dense_10, _init_arg_41, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_7778d98cb3b8495eb180ead98c1407c8(_frontier_0, _frontier_alt_8, _frontier_in_dense_10, _unvisited_alt_17, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_in_dense_19, _init_arg_41)
    __frontier_0_alt_40 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_41[]))), Int(_init_arg_41[])))
    _init_arg_41 = glam_release!(_init_arg_41, glam_args)
    ___frontier_0_alt_40_nnz_count_43 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_0_in_dense_42 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_0_alt_40, __frontier_0_in_dense_42, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_b3b1a065d484450bb72480b400751593(__frontier_0_alt_40, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, nonempty, unvisited, __frontier_0_in_dense_42)
    _G_stored_45 = glam_dimension_size(G, 1)
    _G_stored_51 = glam_dimension_size(G, 1)
    _G_stored_58 = glam_dimension_size(G, 1)
    _G_stored_65 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_0_in_dense_42 = glam_release!(__frontier_0_in_dense_42, glam_args)
        if _frontier_in_dense_10[]
            _frontier_in_dense_10 = glam_release!(_frontier_in_dense_10, glam_args)
            if _unvisited_in_dense_19[]
                _unvisited_in_dense_19 = glam_release!(_unvisited_in_dense_19, glam_args)
                _unvisited_stored_22 = glam_nnz(unvisited, _unvisited_nnz_count_20, 0)
                _unvisited_est_23 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_21 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_21, G, frontier, level, level_idx, unvisited, ) = kernel_184be05c71594d899957882cf8055047(_unvisited_stored_22, _frontier_alt_8, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_alt_17, G, frontier, level, level_idx, _unvisited_est_23, _unvisited_use_dense_21)
                _unvisited_est_23 = glam_release!(_unvisited_est_23, glam_args)
                _unvisited_stored_22 = glam_release!(_unvisited_stored_22, glam_args)
                if _unvisited_use_dense_21[]
                    _unvisited_nnz_delta_322 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_20, ) = kernel_97d41545ea74453b8118f7a34ea5df99(level, _frontier_alt_8, level_idx, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_alt_17, G, frontier, _unvisited_nnz_count_20, _unvisited_nnz_delta_322, finch_size(level, 0))
                    _unvisited_nnz_delta_322 = glam_release!(_unvisited_nnz_delta_322, glam_args)
                    _unvisited_use_dense_21 = glam_release!(_unvisited_use_dense_21, glam_args)
                    _unvisited_stored_24 = glam_nnz(unvisited, _unvisited_nnz_count_20, 0)
                    _unvisited_use_dense_21 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_25 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_to_sparse_25, _unvisited_use_dense_21, G, frontier, level, level_idx, unvisited, ) = kernel_3290f69eb83349338a1e6289d0191fd1(_unvisited_stored_24, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, frontier, level, level_idx, _unvisited_use_dense_21, _unvisited_to_sparse_25)
                    _unvisited_stored_24 = glam_release!(_unvisited_stored_24, glam_args)
                    if _unvisited_to_sparse_25[]
                        _unvisited_to_sparse_25 = glam_release!(_unvisited_to_sparse_25, glam_args)
                        _unvisited_alt_17 = glam_release!(_unvisited_alt_17, glam_args)
                        _unvisited_alt_17 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_21, G, frontier, level, level_idx, unvisited, ) = kernel_6fe5f38ef06344b6aaa8e023fa88b921(unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_use_dense_21, G, frontier, level, level_idx, _unvisited_alt_17, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_25 = glam_release!(_unvisited_to_sparse_25, glam_args)
                    end
                else
                    _unvisited_alt_17 = glam_release!(_unvisited_alt_17, glam_args)
                    _unvisited_alt_17 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_21, G, frontier, level, level_idx, unvisited, ) = kernel_b8ccfa12c42240f0a610475a3bd47bad(level, _frontier_alt_8, level_idx, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_use_dense_21, G, frontier, _unvisited_alt_17, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_19 = glam_release!(_unvisited_in_dense_19, glam_args)
                __unvisited_alt_17_stored_26 = glam_dimension_size(_unvisited_alt_17, 0)
                _unvisited_est_27 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_21 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_21, G, frontier, level, level_idx, unvisited, ) = kernel_184be05c71594d899957882cf8055047(__unvisited_alt_17_stored_26, _frontier_alt_8, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_alt_17, G, frontier, level, level_idx, _unvisited_est_27, _unvisited_use_dense_21)
                __unvisited_alt_17_stored_26 = glam_release!(__unvisited_alt_17_stored_26, glam_args)
                _unvisited_est_27 = glam_release!(_unvisited_est_27, glam_args)
                if _unvisited_use_dense_21[]
                    _unvisited_nnz_count_20 = glam_release!(_unvisited_nnz_count_20, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_20 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_20, ) = kernel_5da4a6cdcece4d42a8e1fff2939a83cf(level, _frontier_alt_8, level_idx, _unvisited_alt_17, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, G, frontier, unvisited, _unvisited_nnz_count_20, finch_size(level, 0))
                    _unvisited_use_dense_21 = glam_release!(_unvisited_use_dense_21, glam_args)
                    _unvisited_stored_28 = glam_nnz(unvisited, _unvisited_nnz_count_20, 0)
                    _unvisited_use_dense_21 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_29 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_to_sparse_29, _unvisited_use_dense_21, G, frontier, level, level_idx, unvisited, ) = kernel_3290f69eb83349338a1e6289d0191fd1(_unvisited_stored_28, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, frontier, level, level_idx, _unvisited_use_dense_21, _unvisited_to_sparse_29)
                    _unvisited_stored_28 = glam_release!(_unvisited_stored_28, glam_args)
                    if _unvisited_to_sparse_29[]
                        _unvisited_to_sparse_29 = glam_release!(_unvisited_to_sparse_29, glam_args)
                        _unvisited_alt_17 = glam_release!(_unvisited_alt_17, glam_args)
                        _unvisited_alt_17 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_21, G, frontier, level, level_idx, unvisited, ) = kernel_6fe5f38ef06344b6aaa8e023fa88b921(unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_use_dense_21, G, frontier, level, level_idx, _unvisited_alt_17, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_29 = glam_release!(_unvisited_to_sparse_29, glam_args)
                    end
                else
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_21, G, frontier, level, level_idx, unvisited, ) = kernel_fac6f5fb2d3c4f89aedccff921a8c43b(level, _frontier_alt_8, level_idx, _unvisited_alt_17, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_use_dense_21, G, frontier, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_19 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, _unvisited_use_dense_21, G, frontier, level, level_idx, unvisited, ) = kernel_3f0d8b4a15f14a9d838d59008f6e0109(_unvisited_use_dense_21, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_19)
            if _unvisited_use_dense_21[]
                _unvisited_use_dense_21 = glam_release!(_unvisited_use_dense_21, glam_args)
                _unvisited_stored_46 = glam_nnz(unvisited, _unvisited_nnz_count_20, 0)
                __frontier_0_est_47 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_44 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, __frontier_0_use_dense_44, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_41522f6ab564493994fa079a9190ec1b(_frontier_alt_8, G, _G_stored_45, _unvisited_stored_46, __frontier_0_alt_40, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_alt_17, _unvisited_in_dense_19, frontier, level, level_idx, unvisited, __frontier_0_est_47, __frontier_0_use_dense_44)
                __frontier_0_est_47 = glam_release!(__frontier_0_est_47, glam_args)
                _unvisited_stored_46 = glam_release!(_unvisited_stored_46, glam_args)
                if __frontier_0_use_dense_44[]
                    ___frontier_0_alt_40_nnz_count_43 = glam_release!(___frontier_0_alt_40_nnz_count_43, glam_args)
                    __frontier_0_alt_40 = glam_release!(__frontier_0_alt_40, glam_args)
                    __frontier_0_alt_40 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_40_nnz_count_43 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_40_nnz_count_43, ) = kernel_0104335dc4f2472bb175ff875e40b044(_frontier_alt_8, G, unvisited, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_alt_17, _unvisited_in_dense_19, frontier, level, level_idx, __frontier_0_alt_40, ___frontier_0_alt_40_nnz_count_43, finch_size(_frontier_alt_8, 0), finch_size(G, 1))
                    __frontier_0_use_dense_44 = glam_release!(__frontier_0_use_dense_44, glam_args)
                    ___frontier_0_alt_40_stored_48 = glam_nnz(__frontier_0_alt_40, ___frontier_0_alt_40_nnz_count_43, 0)
                    __frontier_0_use_dense_44 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_49 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_40, __frontier_0_to_sparse_49, __frontier_0_use_dense_44, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_8c7758d3a06947159ab6fd84c8452314(___frontier_0_alt_40_stored_48, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_44, __frontier_0_to_sparse_49)
                    ___frontier_0_alt_40_stored_48 = glam_release!(___frontier_0_alt_40_stored_48, glam_args)
                    if __frontier_0_to_sparse_49[]
                        __frontier_0_to_sparse_49 = glam_release!(__frontier_0_to_sparse_49, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_40, 0), ))
                        (__frontier_0_alt_40, __frontier_0_use_dense_44, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_c3ae0bdacf0740e1b0947b9cb1647149(__frontier_0_alt_40, __frontier_0_use_dense_44, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_40, 0))
                    else
                        __frontier_0_to_sparse_49 = glam_release!(__frontier_0_to_sparse_49, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_40, __frontier_0_use_dense_44, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_68b2f582648144df9cff5de03e4b99d9(_frontier_alt_8, G, unvisited, __frontier_0_alt_40, __frontier_0_use_dense_44, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _unvisited_alt_17, _unvisited_in_dense_19, frontier, level, level_idx, _frontier_0, finch_size(_frontier_alt_8, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_42 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_017460ac8ace4e8d84c39e6b2ebeced5(__frontier_0_use_dense_44, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_42)
                __frontier_0_use_dense_44 = glam_release!(__frontier_0_use_dense_44, glam_args)
            else
                _unvisited_use_dense_21 = glam_release!(_unvisited_use_dense_21, glam_args)
                __unvisited_alt_17_stored_52 = glam_dimension_size(_unvisited_alt_17, 0)
                __frontier_0_est_53 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_50 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, __frontier_0_use_dense_50, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_4f3d7bf527a749bc9a884afbf69ba048(_frontier_alt_8, G, _G_stored_51, __unvisited_alt_17_stored_52, __frontier_0_alt_40, _G_stored_45, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_alt_17, _unvisited_in_dense_19, frontier, level, level_idx, unvisited, __frontier_0_est_53, __frontier_0_use_dense_50)
                __frontier_0_est_53 = glam_release!(__frontier_0_est_53, glam_args)
                __unvisited_alt_17_stored_52 = glam_release!(__unvisited_alt_17_stored_52, glam_args)
                if __frontier_0_use_dense_50[]
                    ___frontier_0_alt_40_nnz_count_43 = glam_release!(___frontier_0_alt_40_nnz_count_43, glam_args)
                    __frontier_0_alt_40 = glam_release!(__frontier_0_alt_40, glam_args)
                    __frontier_0_alt_40 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_40_nnz_count_43 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_40_nnz_count_43, ) = kernel_c451522fdcf744f29f883406d7a76d3f(_frontier_alt_8, G, _unvisited_alt_17, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_in_dense_19, frontier, level, level_idx, unvisited, __frontier_0_alt_40, ___frontier_0_alt_40_nnz_count_43, finch_size(_frontier_alt_8, 0), finch_size(G, 1))
                    __frontier_0_use_dense_50 = glam_release!(__frontier_0_use_dense_50, glam_args)
                    ___frontier_0_alt_40_stored_54 = glam_nnz(__frontier_0_alt_40, ___frontier_0_alt_40_nnz_count_43, 0)
                    __frontier_0_use_dense_50 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_55 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_40, __frontier_0_to_sparse_55, __frontier_0_use_dense_50, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_8c7758d3a06947159ab6fd84c8452314(___frontier_0_alt_40_stored_54, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_50, __frontier_0_to_sparse_55)
                    ___frontier_0_alt_40_stored_54 = glam_release!(___frontier_0_alt_40_stored_54, glam_args)
                    if __frontier_0_to_sparse_55[]
                        __frontier_0_to_sparse_55 = glam_release!(__frontier_0_to_sparse_55, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_40, 0), ))
                        (__frontier_0_alt_40, __frontier_0_use_dense_50, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_c3ae0bdacf0740e1b0947b9cb1647149(__frontier_0_alt_40, __frontier_0_use_dense_50, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_40, 0))
                    else
                        __frontier_0_to_sparse_55 = glam_release!(__frontier_0_to_sparse_55, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_40, __frontier_0_use_dense_50, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_b176a322c4e54752a27ac2aa95543b06(_frontier_alt_8, G, _unvisited_alt_17, __frontier_0_alt_40, __frontier_0_use_dense_50, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _unvisited_in_dense_19, frontier, level, level_idx, unvisited, _frontier_0, finch_size(_frontier_alt_8, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_42 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_017460ac8ace4e8d84c39e6b2ebeced5(__frontier_0_use_dense_50, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_42)
                __frontier_0_use_dense_50 = glam_release!(__frontier_0_use_dense_50, glam_args)
            end
        else
            _frontier_in_dense_10 = glam_release!(_frontier_in_dense_10, glam_args)
            _frontier_stored_70 = glam_dimension_size(frontier, 0)
            if _unvisited_in_dense_19[]
                _unvisited_in_dense_19 = glam_release!(_unvisited_in_dense_19, glam_args)
                _unvisited_stored_31 = glam_nnz(unvisited, _unvisited_nnz_count_20, 0)
                _unvisited_est_32 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_30 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_30, G, frontier, level, level_idx, unvisited, ) = kernel_27a76849760b4558a4892801f38262ce(_unvisited_stored_31, frontier, _frontier_stored_70, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, level, level_idx, _unvisited_est_32, _unvisited_use_dense_30)
                _frontier_stored_70 = glam_release!(_frontier_stored_70, glam_args)
                _unvisited_est_32 = glam_release!(_unvisited_est_32, glam_args)
                _unvisited_stored_31 = glam_release!(_unvisited_stored_31, glam_args)
                if _unvisited_use_dense_30[]
                    _unvisited_nnz_delta_1263 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_20, ) = kernel_8f92d462b90f4a629549855398012fe7(level, frontier, level_idx, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, _unvisited_nnz_count_20, _unvisited_nnz_delta_1263, finch_size(level, 0))
                    _unvisited_nnz_delta_1263 = glam_release!(_unvisited_nnz_delta_1263, glam_args)
                    _unvisited_use_dense_30 = glam_release!(_unvisited_use_dense_30, glam_args)
                    _unvisited_stored_33 = glam_nnz(unvisited, _unvisited_nnz_count_20, 0)
                    _unvisited_use_dense_30 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_34 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_to_sparse_34, _unvisited_use_dense_30, G, frontier, level, level_idx, unvisited, ) = kernel_3290f69eb83349338a1e6289d0191fd1(_unvisited_stored_33, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, frontier, level, level_idx, _unvisited_use_dense_30, _unvisited_to_sparse_34)
                    _unvisited_stored_33 = glam_release!(_unvisited_stored_33, glam_args)
                    if _unvisited_to_sparse_34[]
                        _unvisited_to_sparse_34 = glam_release!(_unvisited_to_sparse_34, glam_args)
                        _unvisited_alt_17 = glam_release!(_unvisited_alt_17, glam_args)
                        _unvisited_alt_17 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_30, G, frontier, level, level_idx, unvisited, ) = kernel_6fe5f38ef06344b6aaa8e023fa88b921(unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_use_dense_30, G, frontier, level, level_idx, _unvisited_alt_17, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_34 = glam_release!(_unvisited_to_sparse_34, glam_args)
                    end
                else
                    _unvisited_alt_17 = glam_release!(_unvisited_alt_17, glam_args)
                    _unvisited_alt_17 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_30, G, frontier, level, level_idx, unvisited, ) = kernel_2c83a66b207f4bb3b27e92cd41f401ca(level, frontier, level_idx, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_use_dense_30, G, _unvisited_alt_17, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_19 = glam_release!(_unvisited_in_dense_19, glam_args)
                __unvisited_alt_17_stored_35 = glam_dimension_size(_unvisited_alt_17, 0)
                _unvisited_est_36 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_30 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_30, G, frontier, level, level_idx, unvisited, ) = kernel_27a76849760b4558a4892801f38262ce(__unvisited_alt_17_stored_35, frontier, _frontier_stored_70, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, level, level_idx, _unvisited_est_36, _unvisited_use_dense_30)
                __unvisited_alt_17_stored_35 = glam_release!(__unvisited_alt_17_stored_35, glam_args)
                _frontier_stored_70 = glam_release!(_frontier_stored_70, glam_args)
                _unvisited_est_36 = glam_release!(_unvisited_est_36, glam_args)
                if _unvisited_use_dense_30[]
                    _unvisited_nnz_count_20 = glam_release!(_unvisited_nnz_count_20, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_20 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_20, ) = kernel_56a058376aea47c384c0d4c95ea15423(level, frontier, level_idx, _unvisited_alt_17, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, G, unvisited, _unvisited_nnz_count_20, finch_size(level, 0))
                    _unvisited_use_dense_30 = glam_release!(_unvisited_use_dense_30, glam_args)
                    _unvisited_stored_37 = glam_nnz(unvisited, _unvisited_nnz_count_20, 0)
                    _unvisited_use_dense_30 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_38 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_to_sparse_38, _unvisited_use_dense_30, G, frontier, level, level_idx, unvisited, ) = kernel_3290f69eb83349338a1e6289d0191fd1(_unvisited_stored_37, unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, frontier, level, level_idx, _unvisited_use_dense_30, _unvisited_to_sparse_38)
                    _unvisited_stored_37 = glam_release!(_unvisited_stored_37, glam_args)
                    if _unvisited_to_sparse_38[]
                        _unvisited_to_sparse_38 = glam_release!(_unvisited_to_sparse_38, glam_args)
                        _unvisited_alt_17 = glam_release!(_unvisited_alt_17, glam_args)
                        _unvisited_alt_17 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_30, G, frontier, level, level_idx, unvisited, ) = kernel_6fe5f38ef06344b6aaa8e023fa88b921(unvisited, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_use_dense_30, G, frontier, level, level_idx, _unvisited_alt_17, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_38 = glam_release!(_unvisited_to_sparse_38, glam_args)
                    end
                else
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_use_dense_30, G, frontier, level, level_idx, unvisited, ) = kernel_a201e7490bb84df8828160b0acf321d9(level, frontier, level_idx, _unvisited_alt_17, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_use_dense_30, G, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_19 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, _unvisited_use_dense_30, G, frontier, level, level_idx, unvisited, ) = kernel_3f0d8b4a15f14a9d838d59008f6e0109(_unvisited_use_dense_30, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_19)
            if _unvisited_use_dense_30[]
                _unvisited_use_dense_30 = glam_release!(_unvisited_use_dense_30, glam_args)
                _frontier_stored_57 = glam_dimension_size(frontier, 0)
                _unvisited_stored_59 = glam_nnz(unvisited, _unvisited_nnz_count_20, 0)
                __frontier_0_est_60 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_56 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, __frontier_0_use_dense_56, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_91fcec302d6d47128d19efe0c7548c05(_frontier_stored_57, G, _G_stored_58, _unvisited_stored_59, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, frontier, level, level_idx, unvisited, __frontier_0_est_60, __frontier_0_use_dense_56)
                __frontier_0_est_60 = glam_release!(__frontier_0_est_60, glam_args)
                _frontier_stored_57 = glam_release!(_frontier_stored_57, glam_args)
                _unvisited_stored_59 = glam_release!(_unvisited_stored_59, glam_args)
                if __frontier_0_use_dense_56[]
                    ___frontier_0_alt_40_nnz_count_43 = glam_release!(___frontier_0_alt_40_nnz_count_43, glam_args)
                    __frontier_0_alt_40 = glam_release!(__frontier_0_alt_40, glam_args)
                    __frontier_0_alt_40 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_40_nnz_count_43 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_40_nnz_count_43, ) = kernel_9e084686478542809cf0497e04c219c0(frontier, G, unvisited, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, level, level_idx, __frontier_0_alt_40, ___frontier_0_alt_40_nnz_count_43, finch_size(frontier, 0), finch_size(G, 1))
                    __frontier_0_use_dense_56 = glam_release!(__frontier_0_use_dense_56, glam_args)
                    ___frontier_0_alt_40_stored_61 = glam_nnz(__frontier_0_alt_40, ___frontier_0_alt_40_nnz_count_43, 0)
                    __frontier_0_use_dense_56 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_62 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_40, __frontier_0_to_sparse_62, __frontier_0_use_dense_56, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_8c7758d3a06947159ab6fd84c8452314(___frontier_0_alt_40_stored_61, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_56, __frontier_0_to_sparse_62)
                    ___frontier_0_alt_40_stored_61 = glam_release!(___frontier_0_alt_40_stored_61, glam_args)
                    if __frontier_0_to_sparse_62[]
                        __frontier_0_to_sparse_62 = glam_release!(__frontier_0_to_sparse_62, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_40, 0), ))
                        (__frontier_0_alt_40, __frontier_0_use_dense_56, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_c3ae0bdacf0740e1b0947b9cb1647149(__frontier_0_alt_40, __frontier_0_use_dense_56, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_40, 0))
                    else
                        __frontier_0_to_sparse_62 = glam_release!(__frontier_0_to_sparse_62, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_40, __frontier_0_use_dense_56, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_de9f9e0d05b3462fad5d159925a6b214(frontier, G, unvisited, __frontier_0_alt_40, __frontier_0_use_dense_56, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, level, level_idx, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_42 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_017460ac8ace4e8d84c39e6b2ebeced5(__frontier_0_use_dense_56, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_42)
                __frontier_0_use_dense_56 = glam_release!(__frontier_0_use_dense_56, glam_args)
            else
                _unvisited_use_dense_30 = glam_release!(_unvisited_use_dense_30, glam_args)
                _frontier_stored_64 = glam_dimension_size(frontier, 0)
                __unvisited_alt_17_stored_66 = glam_dimension_size(_unvisited_alt_17, 0)
                __frontier_0_est_67 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_63 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, __frontier_0_use_dense_63, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_610526e46f404e52b57c34e2a198fbf5(_frontier_stored_64, G, _G_stored_65, __unvisited_alt_17_stored_66, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, frontier, level, level_idx, unvisited, __frontier_0_est_67, __frontier_0_use_dense_63)
                __frontier_0_est_67 = glam_release!(__frontier_0_est_67, glam_args)
                __unvisited_alt_17_stored_66 = glam_release!(__unvisited_alt_17_stored_66, glam_args)
                _frontier_stored_64 = glam_release!(_frontier_stored_64, glam_args)
                if __frontier_0_use_dense_63[]
                    ___frontier_0_alt_40_nnz_count_43 = glam_release!(___frontier_0_alt_40_nnz_count_43, glam_args)
                    __frontier_0_alt_40 = glam_release!(__frontier_0_alt_40, glam_args)
                    __frontier_0_alt_40 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_40_nnz_count_43 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_40_nnz_count_43, ) = kernel_a2b592180f424f0fb8b638da6c629ca2(frontier, G, _unvisited_alt_17, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_in_dense_19, level, level_idx, unvisited, __frontier_0_alt_40, ___frontier_0_alt_40_nnz_count_43, finch_size(frontier, 0), finch_size(G, 1))
                    __frontier_0_use_dense_63 = glam_release!(__frontier_0_use_dense_63, glam_args)
                    ___frontier_0_alt_40_stored_68 = glam_nnz(__frontier_0_alt_40, ___frontier_0_alt_40_nnz_count_43, 0)
                    __frontier_0_use_dense_63 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_69 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_40, __frontier_0_to_sparse_69, __frontier_0_use_dense_63, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_8c7758d3a06947159ab6fd84c8452314(___frontier_0_alt_40_stored_68, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_63, __frontier_0_to_sparse_69)
                    ___frontier_0_alt_40_stored_68 = glam_release!(___frontier_0_alt_40_stored_68, glam_args)
                    if __frontier_0_to_sparse_69[]
                        __frontier_0_to_sparse_69 = glam_release!(__frontier_0_to_sparse_69, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_40, 0), ))
                        (__frontier_0_alt_40, __frontier_0_use_dense_63, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_c3ae0bdacf0740e1b0947b9cb1647149(__frontier_0_alt_40, __frontier_0_use_dense_63, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_40, 0))
                    else
                        __frontier_0_to_sparse_69 = glam_release!(__frontier_0_to_sparse_69, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_40, __frontier_0_use_dense_63, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_1e9002e47c41421db3557522b8ff9e24(frontier, G, _unvisited_alt_17, __frontier_0_alt_40, __frontier_0_use_dense_63, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_alt_8, _unvisited_in_dense_19, level, level_idx, unvisited, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_42 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_017460ac8ace4e8d84c39e6b2ebeced5(__frontier_0_use_dense_63, __frontier_0_alt_40, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_42)
                __frontier_0_use_dense_63 = glam_release!(__frontier_0_use_dense_63, glam_args)
            end
        end
        if __frontier_0_in_dense_42[]
            __frontier_0_stored_13 = glam_nnz(__frontier_0_alt_40, ___frontier_0_alt_40_nnz_count_43, 0)
            _frontier_est_14 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_12 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_e42afa1c0f6543f78eb2d3f1088f1fcd(__frontier_0_stored_13, _frontier_alt_8, __frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, _frontier_est_14, _frontier_use_dense_12)
            __frontier_0_stored_13 = glam_release!(__frontier_0_stored_13, glam_args)
            _frontier_est_14 = glam_release!(_frontier_est_14, glam_args)
            if _frontier_use_dense_12[]
                __frontier_alt_8_nnz_count_11 = glam_release!(__frontier_alt_8_nnz_count_11, glam_args)
                _frontier_alt_8 = glam_release!(_frontier_alt_8, glam_args)
                _frontier_alt_8 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_0_alt_40, 0), ))
                __frontier_alt_8_nnz_count_11 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, __frontier_alt_8_nnz_count_11, ) = kernel_2f15b7ba787c4d5093302517e7f12372(__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, _frontier_alt_8, __frontier_alt_8_nnz_count_11, finch_size(__frontier_0_alt_40, 0))
                _frontier_use_dense_12 = glam_release!(_frontier_use_dense_12, glam_args)
                __frontier_alt_8_stored_15 = glam_nnz(_frontier_alt_8, __frontier_alt_8_nnz_count_11, 0)
                _frontier_use_dense_12 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_to_sparse_16, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_fd3a50d6abb74cb3b16d622673149301(__frontier_alt_8_stored_15, _frontier_alt_8, __frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, _frontier_use_dense_12, _frontier_to_sparse_16)
                __frontier_alt_8_stored_15 = glam_release!(__frontier_alt_8_stored_15, glam_args)
                if _frontier_to_sparse_16[]
                    _frontier_to_sparse_16 = glam_release!(_frontier_to_sparse_16, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_40, 0), ))
                    (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_1b12c3c90dc84063935274a88c4507e4(__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, level, level_idx, unvisited, frontier, finch_size(__frontier_0_alt_40, 0))
                else
                    _frontier_to_sparse_16 = glam_release!(_frontier_to_sparse_16, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_40, 0), ))
                (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_1b12c3c90dc84063935274a88c4507e4(__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, level, level_idx, unvisited, frontier, finch_size(__frontier_0_alt_40, 0))
            end
        else
            __frontier_0_stored_13 = glam_dimension_size(_frontier_0, 0)
            _frontier_est_14 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_12 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_e42afa1c0f6543f78eb2d3f1088f1fcd(__frontier_0_stored_13, _frontier_alt_8, __frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, _frontier_est_14, _frontier_use_dense_12)
            __frontier_0_stored_13 = glam_release!(__frontier_0_stored_13, glam_args)
            _frontier_est_14 = glam_release!(_frontier_est_14, glam_args)
            if _frontier_use_dense_12[]
                __frontier_alt_8_nnz_count_11 = glam_release!(__frontier_alt_8_nnz_count_11, glam_args)
                _frontier_alt_8 = glam_release!(_frontier_alt_8, glam_args)
                _frontier_alt_8 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_0, 0), ))
                __frontier_alt_8_nnz_count_11 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, __frontier_alt_8_nnz_count_11, ) = kernel_303ca609e2d14cf28e60730b4610e9db(_frontier_0, __frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, _frontier_alt_8, __frontier_alt_8_nnz_count_11, finch_size(_frontier_0, 0))
                _frontier_use_dense_12 = glam_release!(_frontier_use_dense_12, glam_args)
                __frontier_alt_8_stored_15 = glam_nnz(_frontier_alt_8, __frontier_alt_8_nnz_count_11, 0)
                _frontier_use_dense_12 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_to_sparse_16, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_fd3a50d6abb74cb3b16d622673149301(__frontier_alt_8_stored_15, _frontier_alt_8, __frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, _frontier_use_dense_12, _frontier_to_sparse_16)
                __frontier_alt_8_stored_15 = glam_release!(__frontier_alt_8_stored_15, glam_args)
                if _frontier_to_sparse_16[]
                    _frontier_to_sparse_16 = glam_release!(_frontier_to_sparse_16, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_8, 0), ))
                    (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_a949761bf56e45afa4cd253e19374cab(_frontier_alt_8, __frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_8, 0))
                else
                    _frontier_to_sparse_16 = glam_release!(_frontier_to_sparse_16, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_290579f013c240dcb656169041f39bb9(_frontier_0, __frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_alt_8, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, level, level_idx, unvisited, frontier, finch_size(_frontier_0, 0))
            end
        end
        _frontier_in_dense_10 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _frontier_use_dense_12, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, ) = kernel_073daebb92764181b65627ec2763ac7a(_frontier_use_dense_12, level_idx, __frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, unvisited, _frontier_in_dense_10)
        if _frontier_use_dense_12[]
            _frontier_use_dense_12 = glam_release!(_frontier_use_dense_12, glam_args)
            __frontier_alt_8_stored_71 = glam_nnz(_frontier_alt_8, __frontier_alt_8_nnz_count_11, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_fd0cdc3687054731be7fb8ba92786d14(__frontier_alt_8_stored_71, __frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_8_stored_71 = glam_release!(__frontier_alt_8_stored_71, glam_args)
        else
            _frontier_use_dense_12 = glam_release!(_frontier_use_dense_12, glam_args)
            _frontier_stored_72 = glam_dimension_size(frontier, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_fd0cdc3687054731be7fb8ba92786d14(_frontier_stored_72, __frontier_0_alt_40, __frontier_0_in_dense_42, _G_stored_45, _G_stored_51, _G_stored_58, _G_stored_65, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _unvisited_alt_17, _unvisited_in_dense_19, G, frontier, level, level_idx, unvisited, nonempty)
            _frontier_stored_72 = glam_release!(_frontier_stored_72, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_0_alt_40_nnz_count_43 = glam_release!(___frontier_0_alt_40_nnz_count_43, glam_args)
    __frontier_0_alt_40 = glam_release!(__frontier_0_alt_40, glam_args)
    __frontier_alt_8_nnz_count_11 = glam_release!(__frontier_alt_8_nnz_count_11, glam_args)
    _G_stored_45 = glam_release!(_G_stored_45, glam_args)
    _G_stored_51 = glam_release!(_G_stored_51, glam_args)
    _G_stored_58 = glam_release!(_G_stored_58, glam_args)
    _G_stored_65 = glam_release!(_G_stored_65, glam_args)
    _frontier_0 = glam_release!(_frontier_0, glam_args)
    _frontier_alt_8 = glam_release!(_frontier_alt_8, glam_args)
    _unvisited_alt_17 = glam_release!(_unvisited_alt_17, glam_args)
    _unvisited_nnz_count_20 = glam_release!(_unvisited_nnz_count_20, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_10[]
        _frontier_in_dense_10 = glam_release!(_frontier_in_dense_10, glam_args)
    else
        _frontier_in_dense_10 = glam_release!(_frontier_in_dense_10, glam_args)
    end
    _unvisited_in_alt_39 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_0_in_dense_42, _unvisited_in_alt_39, level, ) = kernel_0399187747884b23928b54d6f54e3193(_unvisited_in_dense_19, __frontier_0_in_dense_42, level, _unvisited_in_alt_39)
    _unvisited_in_dense_19 = glam_release!(_unvisited_in_dense_19, glam_args)
    if _unvisited_in_alt_39[]
        _unvisited_in_alt_39 = glam_release!(_unvisited_in_alt_39, glam_args)
    else
        _unvisited_in_alt_39 = glam_release!(_unvisited_in_alt_39, glam_args)
    end
    if __frontier_0_in_dense_42[]
        __frontier_0_in_dense_42 = glam_release!(__frontier_0_in_dense_42, glam_args)
    else
        __frontier_0_in_dense_42 = glam_release!(__frontier_0_in_dense_42, glam_args)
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
