module Glam_multi_source_bfs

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#6333 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6334 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6333, #init_arg#6334, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_12c43e0ab8cd4f56ad81a19ac64c62be_scalars(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

function kernel_12c43e0ab8cd4f56ad81a19ac64c62be(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_12c43e0ab8cd4f56ad81a19ac64c62be_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#6335 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6336 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6335, #init_arg#6336, G, S, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_96a1859e81db4e25954cf6de3684623f_scalars(v0,v1,v2,v3,v4)
        v3[] := finch_size(v0,0)
        v4[] := finch_size(v1,0)
        return v3,v4,v1,v0,v2
    end
end)

function kernel_96a1859e81db4e25954cf6de3684623f(v0, v1, v2, v3, v4)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_results = kernel_96a1859e81db4e25954cf6de3684623f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#6337 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6338 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6337, #init_arg#6338, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_eef54866f33d49fbb79e9efef6b44a5b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v4 .= false
        for v19 = 1:v9
            for v20 = 1:v10
                let v21 = v0[v20,v19]
                    if !isequal(v21,false)
                        v4[v20,v19] <<Finch.initwrite(false)>>= v21
                    end
                end
            end
        end
        for v22 = 1:v11
            for v23 = 1:v12
                v1[v23,v22] := true
            end
        end
        v5[] := 1
        v6[] := true
        v7[] := finch_size(v4,0)
        v8[] := finch_size(v4,1)
        return v7,v8,v2,v4,v3,v5,v6,v1
    end
end)

function kernel_eef54866f33d49fbb79e9efef6b44a5b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_eef54866f33d49fbb79e9efef6b44a5b_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 3
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#6344 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6345 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#6330, #init_arg#6344, #init_arg#6345, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_8f0ad51ba22a456b851d1447e5658b56_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := finch_size(v0,0)
        v8[] := finch_size(v0,1)
        return v1,v7,v8,v2,v0,v3,v4,v5,v6
    end
end)

function kernel_8f0ad51ba22a456b851d1447e5658b56(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_8f0ad51ba22a456b851d1447e5658b56_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 4
# arguments: #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6346 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#6356 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6357 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#6330, #frontier_alt#6343, #frontier_in_dense#6346, #init_arg#6356, #init_arg#6357, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_9083ef9fa5154e81bb2c3f8245e12d8d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := false
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v0,v1,v8,v9,v10,v2,v3,v4,v5,v6,v7
    end
end)

function kernel_9083ef9fa5154e81bb2c3f8245e12d8d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_9083ef9fa5154e81bb2c3f8245e12d8d_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 5
# arguments: ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6346 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_in_dense#6346, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_aef3ec71b6f148f695e3a0e817e91f07_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_aef3ec71b6f148f695e3a0e817e91f07(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_aef3ec71b6f148f695e3a0e817e91f07_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 6
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6330_alt#6355, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_7a76b58ca74542dbae10dd13a4558cc0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v22 = 1:v8
            for v23 = 1:v9
                let v24 = v1[v23,v22]
                    v0[v23,v22] |= (v24 * v2[])
                    v3[v23,v22] &= !(v24)
                end
            end
        end
        return v4,v5,v1,v6,v7,v0,v2,v3
    end
end)

function kernel_7a76b58ca74542dbae10dd13a4558cc0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_7a76b58ca74542dbae10dd13a4558cc0_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, v9)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6330_est#6362 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6330_use_dense#6360 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_use_dense#6360, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d510c8d7b803459e82a0f0384d6f458f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],finch_size(v1,1)),1)),(finch_size(v4,0) * finch_size(v4,1)))
        v10[] := (v9[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v4,v10,v5,v0,v2,v6,v7,v8,v1
    end
end)

function kernel_d510c8d7b803459e82a0f0384d6f458f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_d510c8d7b803459e82a0f0384d6f458f_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 8
# arguments: #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#6330_alt#6355_nnz_count#6359 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6330_alt#6355, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited, ###frontier#6330_alt#6355_nnz_count#6359
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_999560c359f3434b8346b7737e6aa5e1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v7 .= false
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v0[v24,v23]
                    if !isequal(v25,false)
                        for v26 = 1:v12
                            v7[v26,v23] |= Finch.and(Finch.and(v25,v1[v26,v24]),v2[v26,v23])
                        end
                    end
                end
            end
        end
        v8 .= 0
        for v27 = 1:v9
            for v28 = 1:v12
                v8[] += !isequal(v7[v28,v27],false)
            end
        end
        return v7,v3,v0,v1,v4,v5,v6,v2,v8
    end
end)

function kernel_999560c359f3434b8346b7737e6aa5e1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_999560c359f3434b8346b7737e6aa5e1_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v12)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 9
# arguments: ###frontier#6330_alt#6355_stored#6363 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6330_alt#6355_stored#6364 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_use_dense#6360 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6330_to_sparse#6365 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_to_sparse#6365, ##frontier#6330_use_dense#6360, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_56aedb408d3a42ce8b723a4608ba34d7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v10[])
        return v2,v11,v10,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_56aedb408d3a42ce8b723a4608ba34d7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_56aedb408d3a42ce8b723a4608ba34d7_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_use_dense#6360 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_use_dense#6360, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_28bccc74a9df4b43a2a8374cd0db529b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= false
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v0[v24,v23]
                    if !isequal(v25,false)
                        v8[v24,v23] <<Finch.initwrite(false)>>= v25
                    end
                end
            end
        end
        return v0,v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

function kernel_28bccc74a9df4b43a2a8374cd0db529b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_28bccc74a9df4b43a2a8374cd0db529b_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, v7, v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 11
# arguments: #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_use_dense#6360 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_use_dense#6360, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_1859593786df436cb5b1897995b812af_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v8 .= false
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v0[v24,v23]
                    if !isequal(v25,false)
                        for v26 = 1:v12
                            let v27 = v2[v26,v23]
                                let v28 = v1[v26,v24]
                                    if !isequal(Finch.and(Finch.and(v25,v28),v27),false)
                                        v8[v26,v23] |= Finch.and(Finch.and(v25,v28),v27)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v8,v0,v1,v5,v6,v7,v2
    end
end)

function kernel_1859593786df436cb5b1897995b812af(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_1859593786df436cb5b1897995b812af_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 12
# arguments: ##frontier#6330_use_dense#6360 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_451e75597b994fb3b7236756ad762801_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= v0[]
        return v1,v9,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_451e75597b994fb3b7236756ad762801(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_451e75597b994fb3b7236756ad762801_scalars(glam_s_v0, v1, v2, v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 13
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6330_alt#6355, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_87fb54a676ed49d58527dc5dde7af277_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v22 = 1:v8
            for v23 = 1:v9
                let v24 = v1[v23,v22]
                    v0[v23,v22] |= (v24 * v2[])
                    v3[v23,v22] &= !(v24)
                end
            end
        end
        return v4,v5,v6,v7,v1,v0,v2,v3
    end
end)

function kernel_87fb54a676ed49d58527dc5dde7af277(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_87fb54a676ed49d58527dc5dde7af277_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, v9)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 14
# arguments: #frontier_stored#6367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#6368 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6330_est#6370 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6330_use_dense#6366 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_use_dense#6366, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_1f62c87177244064943cc737617e0466_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min(((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],finch_size(v1,1)),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v12[] := (v11[] > (0.04 * (finch_size(v5,0) * finch_size(v5,1))))
        return v5,v12,v6,v7,v3,v8,v9,v10,v1
    end
end)

function kernel_1f62c87177244064943cc737617e0466(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_1f62c87177244064943cc737617e0466_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 15
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#6330_alt#6355_nnz_count#6359 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6330_alt#6355, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited, ###frontier#6330_alt#6355_nnz_count#6359
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_575b2413fcfd4d35819dfc0b4a13a6ac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v7 .= false
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v0[v24,v23]
                    if !isequal(v25,false)
                        for v26 = 1:v12
                            v7[v26,v23] |= Finch.and(Finch.and(v25,v1[v26,v24]),v2[v26,v23])
                        end
                    end
                end
            end
        end
        v8 .= 0
        for v27 = 1:v9
            for v28 = 1:v12
                v8[] += !isequal(v7[v28,v27],false)
            end
        end
        return v7,v3,v4,v1,v0,v5,v6,v2,v8
    end
end)

function kernel_575b2413fcfd4d35819dfc0b4a13a6ac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_575b2413fcfd4d35819dfc0b4a13a6ac_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v12)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 16
# arguments: ###frontier#6330_alt#6355_stored#6371 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6330_alt#6355_stored#6372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_use_dense#6366 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6330_to_sparse#6373 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_to_sparse#6373, ##frontier#6330_use_dense#6366, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
# reuses kernel_56aedb408d3a42ce8b723a4608ba34d7

# block kernel 17
# arguments: ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_use_dense#6366 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_use_dense#6366, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
# reuses kernel_28bccc74a9df4b43a2a8374cd0db529b

# block kernel 18
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_use_dense#6366 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_use_dense#6366, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_368acb6c820e487fbf6bb131c11aa822_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v8 .= false
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v0[v24,v23]
                    if !isequal(v25,false)
                        for v26 = 1:v12
                            let v27 = v2[v26,v23]
                                let v28 = v1[v26,v24]
                                    if !isequal(Finch.and(Finch.and(v25,v28),v27),false)
                                        v8[v26,v23] |= Finch.and(Finch.and(v25,v28),v27)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v8,v5,v1,v0,v6,v7,v2
    end
end)

function kernel_368acb6c820e487fbf6bb131c11aa822(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_368acb6c820e487fbf6bb131c11aa822_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 19
# arguments: ##frontier#6330_use_dense#6366 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited
# reuses kernel_451e75597b994fb3b7236756ad762801

# block kernel 20
# arguments: ##frontier#6330_stored#6349 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6330_stored#6350 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#6351 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#6348 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_use_dense#6348, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0fe92ebc2a9747ecacdcb9b2abe671c9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min((max(v0[],1) * max(v1[],1)),(finch_size(v2,0) * finch_size(v2,1)))
        v12[] := (v11[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v2,v12,v6,v7,v8,v9,v10
    end
end)

function kernel_0fe92ebc2a9747ecacdcb9b2abe671c9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_0fe92ebc2a9747ecacdcb9b2abe671c9_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 21
# arguments: ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#6343_nnz_count#6347 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited, ##frontier_alt#6343_nnz_count#6347
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_698493d40a4b4cb78b3552b417027488_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v8 .= false
        v9 .= 0
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    v8[v25,v24] <<Finch.initwrite(false)>>= v26
                    v9[] += !isequal(v26,false)
                end
            end
        end
        return v0,v1,v2,v8,v3,v4,v5,v6,v7,v9
    end
end)

function kernel_698493d40a4b4cb78b3552b417027488(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_698493d40a4b4cb78b3552b417027488_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 22
# arguments: ##frontier_alt#6343_stored#6352 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#6343_stored#6353 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6348 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#6354 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_to_sparse#6354, #frontier_use_dense#6348, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_74c0cd2cab6c4d52b0a39726f8c8d283_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v3,v4,v5,v2,v12,v11,v6,v7,v8,v9,v10
    end
end)

function kernel_74c0cd2cab6c4d52b0a39726f8c8d283(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_74c0cd2cab6c4d52b0a39726f8c8d283_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 23
# arguments: ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6348 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_use_dense#6348, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_22951cce72c84d6ba44950133039f8ea_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,false)
                        v9[v25,v24] <<Finch.initwrite(false)>>= v26
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v9,v6,v7,v8
    end
end)

function kernel_22951cce72c84d6ba44950133039f8ea(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_22951cce72c84d6ba44950133039f8ea_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 24
# arguments: ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6348 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_use_dense#6348, G, frontier, level, level_idx, unvisited
# reuses kernel_22951cce72c84d6ba44950133039f8ea

# block kernel 25
# arguments: ##frontier#6330_stored#6349 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6330_stored#6350 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#6351 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#6348 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_use_dense#6348, G, frontier, level, level_idx, unvisited
# reuses kernel_0fe92ebc2a9747ecacdcb9b2abe671c9

# block kernel 26
# arguments: #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#6343_nnz_count#6347 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, G, frontier, level, level_idx, unvisited, ##frontier_alt#6343_nnz_count#6347
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_80493406de7a4f048dada088eaf09b90_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v8 .= false
        v9 .= 0
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    v8[v25,v24] <<Finch.initwrite(false)>>= v26
                    v9[] += !isequal(v26,false)
                end
            end
        end
        return v1,v2,v0,v8,v3,v4,v5,v6,v7,v9
    end
end)

function kernel_80493406de7a4f048dada088eaf09b90(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_80493406de7a4f048dada088eaf09b90_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 27
# arguments: ##frontier_alt#6343_stored#6352 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#6343_stored#6353 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6348 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#6354 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_to_sparse#6354, #frontier_use_dense#6348, G, frontier, level, level_idx, unvisited
# reuses kernel_74c0cd2cab6c4d52b0a39726f8c8d283

# block kernel 28
# arguments: #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6348 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_use_dense#6348, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_039bba7b5c5c419aa03e166f22d66a05_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,false)
                        v9[v25,v24] <<Finch.initwrite(false)>>= v26
                    end
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v9,v6,v7,v8
    end
end)

function kernel_039bba7b5c5c419aa03e166f22d66a05(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_039bba7b5c5c419aa03e166f22d66a05_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 29
# arguments: #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6348 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_use_dense#6348, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_73fdc574a9ec4e8babd4a15fcd1b68ac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,false)
                        v9[v25,v24] <<Finch.initwrite(false)>>= v26
                    end
                end
            end
        end
        return v1,v2,v0,v3,v4,v5,v9,v6,v7,v8
    end
end)

function kernel_73fdc574a9ec4e8babd4a15fcd1b68ac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_73fdc574a9ec4e8babd4a15fcd1b68ac_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 30
# arguments: #frontier_use_dense#6348 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6346 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_in_dense#6346, #frontier_use_dense#6348, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_740ccb80fb384e418967a3f0fa65a2fd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v10,v0,v6,v7,v8,v1,v9
    end
end)

function kernel_740ccb80fb384e418967a3f0fa65a2fd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_740ccb80fb384e418967a3f0fa65a2fd_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 31
# arguments: ##frontier_alt#6343_stored#6375 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6346 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_in_dense#6346, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4fe03850f89a439ca98c26ef8a9b1d53_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v11,v10
    end
end)

function kernel_4fe03850f89a439ca98c26ef8a9b1d53(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_4fe03850f89a439ca98c26ef8a9b1d53_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 32
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_alt#6355 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6330_in_dense#6358 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6330 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6343 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6346 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6330_alt#6355, ##frontier#6330_in_dense#6358, #frontier#6330, #frontier_alt#6343, #frontier_in_dense#6346, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_ce7526a25e9b48338c75bdc183324e77_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                v10[] |= v0[v26,v25]
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v10,v9
    end
end)

function kernel_ce7526a25e9b48338c75bdc183324e77(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_ce7526a25e9b48338c75bdc183324e77_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_bfs(G, S)
    local _init_arg_6333, _init_arg_6334, level, _init_arg_6335, _init_arg_6336, unvisited, frontier, level_idx, nonempty, _init_arg_6337, _init_arg_6338, _frontier_6330, _init_arg_6344, _init_arg_6345, _frontier_alt_6343, __frontier_alt_6343_nnz_count_6347, _frontier_in_dense_6346, _init_arg_6356, _init_arg_6357, __frontier_6330_alt_6355, ___frontier_6330_alt_6355_nnz_count_6359, __frontier_6330_in_dense_6358, _G_stored_6361, __frontier_6330_est_6362, __frontier_6330_use_dense_6360, ___frontier_6330_alt_6355_stored_6363, ___frontier_6330_alt_6355_stored_6364, __frontier_6330_to_sparse_6365, _frontier_stored_6367, _frontier_stored_6368, _G_stored_6369, __frontier_6330_est_6370, __frontier_6330_use_dense_6366, ___frontier_6330_alt_6355_stored_6371, ___frontier_6330_alt_6355_stored_6372, __frontier_6330_to_sparse_6373, __frontier_6330_stored_6349, __frontier_6330_stored_6350, _frontier_est_6351, _frontier_use_dense_6348, __frontier_alt_6343_stored_6352, __frontier_alt_6343_stored_6353, _frontier_to_sparse_6354, __frontier_alt_6343_stored_6375
    glam_args = (G, S, )
    _init_arg_6333 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6334 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6333, _init_arg_6334, G, S, ) = kernel_12c43e0ab8cd4f56ad81a19ac64c62be(S, G, _init_arg_6333, _init_arg_6334)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_6333[]) * Int(_init_arg_6334[]))), Int(_init_arg_6334[])), Int(_init_arg_6333[])))
    _init_arg_6333 = glam_release!(_init_arg_6333, glam_args)
    _init_arg_6334 = glam_release!(_init_arg_6334, glam_args)
    _init_arg_6335 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6336 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6335, _init_arg_6336, G, S, level, ) = kernel_96a1859e81db4e25954cf6de3684623f(S, G, level, _init_arg_6335, _init_arg_6336)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6335[]) * Int(_init_arg_6336[]))), Int(_init_arg_6336[])), Int(_init_arg_6335[])))
    _init_arg_6335 = glam_release!(_init_arg_6335, glam_args)
    _init_arg_6336 = glam_release!(_init_arg_6336, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_6337 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6338 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6337, _init_arg_6338, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_eef54866f33d49fbb79e9efef6b44a5b(S, unvisited, G, level, frontier, level_idx, nonempty, _init_arg_6337, _init_arg_6338, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _frontier_6330 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6337[]) * Int(_init_arg_6338[]))), Int(_init_arg_6338[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_6337[]) + 1)), zeros(Bool, Int(_init_arg_6337[]) * Int(_init_arg_6338[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_6337[])))
    _init_arg_6337 = glam_release!(_init_arg_6337, glam_args)
    _init_arg_6338 = glam_release!(_init_arg_6338, glam_args)
    _init_arg_6344 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6345 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_6330, _init_arg_6344, _init_arg_6345, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_8f0ad51ba22a456b851d1447e5658b56(frontier, _frontier_6330, G, level, level_idx, nonempty, unvisited, _init_arg_6344, _init_arg_6345)
    _frontier_alt_6343 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6344[]) * Int(_init_arg_6345[]))), Int(_init_arg_6345[])), Int(_init_arg_6344[])))
    _init_arg_6344 = glam_release!(_init_arg_6344, glam_args)
    _init_arg_6345 = glam_release!(_init_arg_6345, glam_args)
    __frontier_alt_6343_nnz_count_6347 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_6346 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_6356 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6357 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_6330, _frontier_alt_6343, _frontier_in_dense_6346, _init_arg_6356, _init_arg_6357, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_9083ef9fa5154e81bb2c3f8245e12d8d(_frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_6346, _init_arg_6356, _init_arg_6357)
    __frontier_6330_alt_6355 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6356[]) * Int(_init_arg_6357[]))), Int(_init_arg_6357[])), Int(_init_arg_6356[])))
    _init_arg_6356 = glam_release!(_init_arg_6356, glam_args)
    _init_arg_6357 = glam_release!(_init_arg_6357, glam_args)
    ___frontier_6330_alt_6355_nnz_count_6359 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_6330_in_dense_6358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_in_dense_6346, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_aef3ec71b6f148f695e3a0e817e91f07(__frontier_6330_alt_6355, _frontier_6330, _frontier_alt_6343, _frontier_in_dense_6346, G, frontier, level, level_idx, nonempty, unvisited, __frontier_6330_in_dense_6358)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_6330_in_dense_6358 = glam_release!(__frontier_6330_in_dense_6358, glam_args)
        if _frontier_in_dense_6346[]
            _frontier_in_dense_6346 = glam_release!(_frontier_in_dense_6346, glam_args)
            (__frontier_6330_alt_6355, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_7a76b58ca74542dbae10dd13a4558cc0(level, _frontier_alt_6343, level_idx, unvisited, __frontier_6330_alt_6355, _frontier_6330, G, frontier, finch_size(level, 0), finch_size(level, 1))
            _G_stored_6361 = glam_dimension_size(G, 1)
            __frontier_6330_est_6362 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __frontier_6330_use_dense_6360 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6330_alt_6355, __frontier_6330_use_dense_6360, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_d510c8d7b803459e82a0f0384d6f458f(_frontier_alt_6343, unvisited, G, _G_stored_6361, __frontier_6330_alt_6355, _frontier_6330, frontier, level, level_idx, __frontier_6330_est_6362, __frontier_6330_use_dense_6360)
            __frontier_6330_est_6362 = glam_release!(__frontier_6330_est_6362, glam_args)
            _G_stored_6361 = glam_release!(_G_stored_6361, glam_args)
            if __frontier_6330_use_dense_6360[]
                ___frontier_6330_alt_6355_nnz_count_6359 = glam_release!(___frontier_6330_alt_6355_nnz_count_6359, glam_args)
                __frontier_6330_alt_6355 = glam_release!(__frontier_6330_alt_6355, glam_args)
                __frontier_6330_alt_6355 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_6343, 0), finch_size(G, 1), ))
                ___frontier_6330_alt_6355_nnz_count_6359 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_6330_alt_6355, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ___frontier_6330_alt_6355_nnz_count_6359, ) = kernel_999560c359f3434b8346b7737e6aa5e1(_frontier_alt_6343, G, unvisited, _frontier_6330, frontier, level, level_idx, __frontier_6330_alt_6355, ___frontier_6330_alt_6355_nnz_count_6359, finch_size(_frontier_alt_6343, 0), finch_size(_frontier_alt_6343, 1), finch_size(G, 1))
                __frontier_6330_use_dense_6360 = glam_release!(__frontier_6330_use_dense_6360, glam_args)
                ___frontier_6330_alt_6355_stored_6363 = glam_nnz(__frontier_6330_alt_6355, ___frontier_6330_alt_6355_nnz_count_6359, 0)
                ___frontier_6330_alt_6355_stored_6364 = glam_nnz(__frontier_6330_alt_6355, ___frontier_6330_alt_6355_nnz_count_6359, 1)
                __frontier_6330_use_dense_6360 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_6330_to_sparse_6365 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6330_alt_6355, __frontier_6330_to_sparse_6365, __frontier_6330_use_dense_6360, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_56aedb408d3a42ce8b723a4608ba34d7(___frontier_6330_alt_6355_stored_6363, ___frontier_6330_alt_6355_stored_6364, __frontier_6330_alt_6355, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, __frontier_6330_use_dense_6360, __frontier_6330_to_sparse_6365)
                ___frontier_6330_alt_6355_stored_6363 = glam_release!(___frontier_6330_alt_6355_stored_6363, glam_args)
                ___frontier_6330_alt_6355_stored_6364 = glam_release!(___frontier_6330_alt_6355_stored_6364, glam_args)
                if __frontier_6330_to_sparse_6365[]
                    __frontier_6330_to_sparse_6365 = glam_release!(__frontier_6330_to_sparse_6365, glam_args)
                    _frontier_6330 = glam_release!(_frontier_6330, glam_args)
                    _frontier_6330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6330_alt_6355, 0), finch_size(__frontier_6330_alt_6355, 1), ))
                    (__frontier_6330_alt_6355, __frontier_6330_use_dense_6360, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_28bccc74a9df4b43a2a8374cd0db529b(__frontier_6330_alt_6355, __frontier_6330_use_dense_6360, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, _frontier_6330, finch_size(__frontier_6330_alt_6355, 0), finch_size(__frontier_6330_alt_6355, 1))
                else
                    __frontier_6330_to_sparse_6365 = glam_release!(__frontier_6330_to_sparse_6365, glam_args)
                end
            else
                _frontier_6330 = glam_release!(_frontier_6330, glam_args)
                _frontier_6330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_6343, 0), finch_size(G, 1), ))
                (__frontier_6330_alt_6355, __frontier_6330_use_dense_6360, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_1859593786df436cb5b1897995b812af(_frontier_alt_6343, G, unvisited, __frontier_6330_alt_6355, __frontier_6330_use_dense_6360, frontier, level, level_idx, _frontier_6330, finch_size(_frontier_alt_6343, 0), finch_size(_frontier_alt_6343, 1), finch_size(G, 1))
            end
            __frontier_6330_in_dense_6358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_451e75597b994fb3b7236756ad762801(__frontier_6330_use_dense_6360, __frontier_6330_alt_6355, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, __frontier_6330_in_dense_6358)
            __frontier_6330_use_dense_6360 = glam_release!(__frontier_6330_use_dense_6360, glam_args)
        else
            _frontier_in_dense_6346 = glam_release!(_frontier_in_dense_6346, glam_args)
            (__frontier_6330_alt_6355, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_87fb54a676ed49d58527dc5dde7af277(level, frontier, level_idx, unvisited, __frontier_6330_alt_6355, _frontier_6330, _frontier_alt_6343, G, finch_size(level, 0), finch_size(level, 1))
            _frontier_stored_6367 = glam_dimension_size(frontier, 0)
            _frontier_stored_6368 = glam_dimension_size(frontier, 1)
            _G_stored_6369 = glam_dimension_size(G, 1)
            __frontier_6330_est_6370 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __frontier_6330_use_dense_6366 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6330_alt_6355, __frontier_6330_use_dense_6366, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_1f62c87177244064943cc737617e0466(_frontier_stored_6367, unvisited, _frontier_stored_6368, G, _G_stored_6369, __frontier_6330_alt_6355, _frontier_6330, _frontier_alt_6343, frontier, level, level_idx, __frontier_6330_est_6370, __frontier_6330_use_dense_6366)
            __frontier_6330_est_6370 = glam_release!(__frontier_6330_est_6370, glam_args)
            _G_stored_6369 = glam_release!(_G_stored_6369, glam_args)
            _frontier_stored_6367 = glam_release!(_frontier_stored_6367, glam_args)
            _frontier_stored_6368 = glam_release!(_frontier_stored_6368, glam_args)
            if __frontier_6330_use_dense_6366[]
                ___frontier_6330_alt_6355_nnz_count_6359 = glam_release!(___frontier_6330_alt_6355_nnz_count_6359, glam_args)
                __frontier_6330_alt_6355 = glam_release!(__frontier_6330_alt_6355, glam_args)
                __frontier_6330_alt_6355 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                ___frontier_6330_alt_6355_nnz_count_6359 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_6330_alt_6355, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ___frontier_6330_alt_6355_nnz_count_6359, ) = kernel_575b2413fcfd4d35819dfc0b4a13a6ac(frontier, G, unvisited, _frontier_6330, _frontier_alt_6343, level, level_idx, __frontier_6330_alt_6355, ___frontier_6330_alt_6355_nnz_count_6359, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                __frontier_6330_use_dense_6366 = glam_release!(__frontier_6330_use_dense_6366, glam_args)
                ___frontier_6330_alt_6355_stored_6371 = glam_nnz(__frontier_6330_alt_6355, ___frontier_6330_alt_6355_nnz_count_6359, 0)
                ___frontier_6330_alt_6355_stored_6372 = glam_nnz(__frontier_6330_alt_6355, ___frontier_6330_alt_6355_nnz_count_6359, 1)
                __frontier_6330_use_dense_6366 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_6330_to_sparse_6373 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6330_alt_6355, __frontier_6330_to_sparse_6373, __frontier_6330_use_dense_6366, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_56aedb408d3a42ce8b723a4608ba34d7(___frontier_6330_alt_6355_stored_6371, ___frontier_6330_alt_6355_stored_6372, __frontier_6330_alt_6355, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, __frontier_6330_use_dense_6366, __frontier_6330_to_sparse_6373)
                ___frontier_6330_alt_6355_stored_6371 = glam_release!(___frontier_6330_alt_6355_stored_6371, glam_args)
                ___frontier_6330_alt_6355_stored_6372 = glam_release!(___frontier_6330_alt_6355_stored_6372, glam_args)
                if __frontier_6330_to_sparse_6373[]
                    __frontier_6330_to_sparse_6373 = glam_release!(__frontier_6330_to_sparse_6373, glam_args)
                    _frontier_6330 = glam_release!(_frontier_6330, glam_args)
                    _frontier_6330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6330_alt_6355, 0), finch_size(__frontier_6330_alt_6355, 1), ))
                    (__frontier_6330_alt_6355, __frontier_6330_use_dense_6366, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_28bccc74a9df4b43a2a8374cd0db529b(__frontier_6330_alt_6355, __frontier_6330_use_dense_6366, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, _frontier_6330, finch_size(__frontier_6330_alt_6355, 0), finch_size(__frontier_6330_alt_6355, 1))
                else
                    __frontier_6330_to_sparse_6373 = glam_release!(__frontier_6330_to_sparse_6373, glam_args)
                end
            else
                _frontier_6330 = glam_release!(_frontier_6330, glam_args)
                _frontier_6330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                (__frontier_6330_alt_6355, __frontier_6330_use_dense_6366, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_368acb6c820e487fbf6bb131c11aa822(frontier, G, unvisited, __frontier_6330_alt_6355, __frontier_6330_use_dense_6366, _frontier_alt_6343, level, level_idx, _frontier_6330, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
            end
            __frontier_6330_in_dense_6358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, ) = kernel_451e75597b994fb3b7236756ad762801(__frontier_6330_use_dense_6366, __frontier_6330_alt_6355, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, __frontier_6330_in_dense_6358)
            __frontier_6330_use_dense_6366 = glam_release!(__frontier_6330_use_dense_6366, glam_args)
        end
        if __frontier_6330_in_dense_6358[]
            __frontier_6330_stored_6349 = glam_nnz(__frontier_6330_alt_6355, ___frontier_6330_alt_6355_nnz_count_6359, 0)
            __frontier_6330_stored_6350 = glam_nnz(__frontier_6330_alt_6355, ___frontier_6330_alt_6355_nnz_count_6359, 1)
            _frontier_est_6351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_6348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_use_dense_6348, G, frontier, level, level_idx, unvisited, ) = kernel_0fe92ebc2a9747ecacdcb9b2abe671c9(__frontier_6330_stored_6349, __frontier_6330_stored_6350, _frontier_alt_6343, __frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, G, frontier, level, level_idx, unvisited, _frontier_est_6351, _frontier_use_dense_6348)
            __frontier_6330_stored_6349 = glam_release!(__frontier_6330_stored_6349, glam_args)
            __frontier_6330_stored_6350 = glam_release!(__frontier_6330_stored_6350, glam_args)
            _frontier_est_6351 = glam_release!(_frontier_est_6351, glam_args)
            if _frontier_use_dense_6348[]
                __frontier_alt_6343_nnz_count_6347 = glam_release!(__frontier_alt_6343_nnz_count_6347, glam_args)
                _frontier_alt_6343 = glam_release!(_frontier_alt_6343, glam_args)
                _frontier_alt_6343 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_6330_alt_6355, 0), finch_size(__frontier_6330_alt_6355, 1), ))
                __frontier_alt_6343_nnz_count_6347 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, __frontier_alt_6343_nnz_count_6347, ) = kernel_698493d40a4b4cb78b3552b417027488(__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, G, frontier, level, level_idx, unvisited, _frontier_alt_6343, __frontier_alt_6343_nnz_count_6347, finch_size(__frontier_6330_alt_6355, 0), finch_size(__frontier_6330_alt_6355, 1))
                _frontier_use_dense_6348 = glam_release!(_frontier_use_dense_6348, glam_args)
                __frontier_alt_6343_stored_6352 = glam_nnz(_frontier_alt_6343, __frontier_alt_6343_nnz_count_6347, 0)
                __frontier_alt_6343_stored_6353 = glam_nnz(_frontier_alt_6343, __frontier_alt_6343_nnz_count_6347, 1)
                _frontier_use_dense_6348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_6354 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_to_sparse_6354, _frontier_use_dense_6348, G, frontier, level, level_idx, unvisited, ) = kernel_74c0cd2cab6c4d52b0a39726f8c8d283(__frontier_alt_6343_stored_6352, __frontier_alt_6343_stored_6353, _frontier_alt_6343, __frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, G, frontier, level, level_idx, unvisited, _frontier_use_dense_6348, _frontier_to_sparse_6354)
                __frontier_alt_6343_stored_6352 = glam_release!(__frontier_alt_6343_stored_6352, glam_args)
                __frontier_alt_6343_stored_6353 = glam_release!(__frontier_alt_6343_stored_6353, glam_args)
                if _frontier_to_sparse_6354[]
                    _frontier_to_sparse_6354 = glam_release!(_frontier_to_sparse_6354, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6330_alt_6355, 0), finch_size(__frontier_6330_alt_6355, 1), ))
                    (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_use_dense_6348, G, frontier, level, level_idx, unvisited, ) = kernel_22951cce72c84d6ba44950133039f8ea(__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_use_dense_6348, G, level, level_idx, unvisited, frontier, finch_size(__frontier_6330_alt_6355, 0), finch_size(__frontier_6330_alt_6355, 1))
                else
                    _frontier_to_sparse_6354 = glam_release!(_frontier_to_sparse_6354, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6330_alt_6355, 0), finch_size(__frontier_6330_alt_6355, 1), ))
                (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_use_dense_6348, G, frontier, level, level_idx, unvisited, ) = kernel_22951cce72c84d6ba44950133039f8ea(__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_use_dense_6348, G, level, level_idx, unvisited, frontier, finch_size(__frontier_6330_alt_6355, 0), finch_size(__frontier_6330_alt_6355, 1))
            end
        else
            __frontier_6330_stored_6349 = glam_dimension_size(_frontier_6330, 0)
            __frontier_6330_stored_6350 = glam_dimension_size(_frontier_6330, 1)
            _frontier_est_6351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_6348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_use_dense_6348, G, frontier, level, level_idx, unvisited, ) = kernel_0fe92ebc2a9747ecacdcb9b2abe671c9(__frontier_6330_stored_6349, __frontier_6330_stored_6350, _frontier_alt_6343, __frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, G, frontier, level, level_idx, unvisited, _frontier_est_6351, _frontier_use_dense_6348)
            __frontier_6330_stored_6349 = glam_release!(__frontier_6330_stored_6349, glam_args)
            __frontier_6330_stored_6350 = glam_release!(__frontier_6330_stored_6350, glam_args)
            _frontier_est_6351 = glam_release!(_frontier_est_6351, glam_args)
            if _frontier_use_dense_6348[]
                __frontier_alt_6343_nnz_count_6347 = glam_release!(__frontier_alt_6343_nnz_count_6347, glam_args)
                _frontier_alt_6343 = glam_release!(_frontier_alt_6343, glam_args)
                _frontier_alt_6343 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_6330, 0), finch_size(_frontier_6330, 1), ))
                __frontier_alt_6343_nnz_count_6347 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, G, frontier, level, level_idx, unvisited, __frontier_alt_6343_nnz_count_6347, ) = kernel_80493406de7a4f048dada088eaf09b90(_frontier_6330, __frontier_6330_alt_6355, __frontier_6330_in_dense_6358, G, frontier, level, level_idx, unvisited, _frontier_alt_6343, __frontier_alt_6343_nnz_count_6347, finch_size(_frontier_6330, 0), finch_size(_frontier_6330, 1))
                _frontier_use_dense_6348 = glam_release!(_frontier_use_dense_6348, glam_args)
                __frontier_alt_6343_stored_6352 = glam_nnz(_frontier_alt_6343, __frontier_alt_6343_nnz_count_6347, 0)
                __frontier_alt_6343_stored_6353 = glam_nnz(_frontier_alt_6343, __frontier_alt_6343_nnz_count_6347, 1)
                _frontier_use_dense_6348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_6354 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_to_sparse_6354, _frontier_use_dense_6348, G, frontier, level, level_idx, unvisited, ) = kernel_74c0cd2cab6c4d52b0a39726f8c8d283(__frontier_alt_6343_stored_6352, __frontier_alt_6343_stored_6353, _frontier_alt_6343, __frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, G, frontier, level, level_idx, unvisited, _frontier_use_dense_6348, _frontier_to_sparse_6354)
                __frontier_alt_6343_stored_6352 = glam_release!(__frontier_alt_6343_stored_6352, glam_args)
                __frontier_alt_6343_stored_6353 = glam_release!(__frontier_alt_6343_stored_6353, glam_args)
                if _frontier_to_sparse_6354[]
                    _frontier_to_sparse_6354 = glam_release!(_frontier_to_sparse_6354, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_6343, 0), finch_size(_frontier_alt_6343, 1), ))
                    (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_use_dense_6348, G, frontier, level, level_idx, unvisited, ) = kernel_039bba7b5c5c419aa03e166f22d66a05(_frontier_alt_6343, __frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_use_dense_6348, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_6343, 0), finch_size(_frontier_alt_6343, 1))
                else
                    _frontier_to_sparse_6354 = glam_release!(_frontier_to_sparse_6354, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_6330, 0), finch_size(_frontier_6330, 1), ))
                (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_use_dense_6348, G, frontier, level, level_idx, unvisited, ) = kernel_73fdc574a9ec4e8babd4a15fcd1b68ac(_frontier_6330, __frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_alt_6343, _frontier_use_dense_6348, G, level, level_idx, unvisited, frontier, finch_size(_frontier_6330, 0), finch_size(_frontier_6330, 1))
            end
        end
        _frontier_in_dense_6346 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_in_dense_6346, _frontier_use_dense_6348, G, frontier, level, level_idx, unvisited, ) = kernel_740ccb80fb384e418967a3f0fa65a2fd(_frontier_use_dense_6348, level_idx, __frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, G, frontier, level, unvisited, _frontier_in_dense_6346)
        if _frontier_use_dense_6348[]
            _frontier_use_dense_6348 = glam_release!(_frontier_use_dense_6348, glam_args)
            __frontier_alt_6343_stored_6375 = glam_nnz(_frontier_alt_6343, __frontier_alt_6343_nnz_count_6347, 1)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_in_dense_6346, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_4fe03850f89a439ca98c26ef8a9b1d53(__frontier_alt_6343_stored_6375, __frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_in_dense_6346, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_6343_stored_6375 = glam_release!(__frontier_alt_6343_stored_6375, glam_args)
        else
            _frontier_use_dense_6348 = glam_release!(_frontier_use_dense_6348, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_in_dense_6346, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_ce7526a25e9b48338c75bdc183324e77(frontier, __frontier_6330_alt_6355, __frontier_6330_in_dense_6358, _frontier_6330, _frontier_alt_6343, _frontier_in_dense_6346, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_6330_alt_6355_nnz_count_6359 = glam_release!(___frontier_6330_alt_6355_nnz_count_6359, glam_args)
    __frontier_6330_alt_6355 = glam_release!(__frontier_6330_alt_6355, glam_args)
    __frontier_alt_6343_nnz_count_6347 = glam_release!(__frontier_alt_6343_nnz_count_6347, glam_args)
    _frontier_6330 = glam_release!(_frontier_6330, glam_args)
    _frontier_alt_6343 = glam_release!(_frontier_alt_6343, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_6346[]
        _frontier_in_dense_6346 = glam_release!(_frontier_in_dense_6346, glam_args)
    else
        _frontier_in_dense_6346 = glam_release!(_frontier_in_dense_6346, glam_args)
    end
    if __frontier_6330_in_dense_6358[]
        __frontier_6330_in_dense_6358 = glam_release!(__frontier_6330_in_dense_6358, glam_args)
    else
        __frontier_6330_in_dense_6358 = glam_release!(__frontier_6330_in_dense_6358, glam_args)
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
