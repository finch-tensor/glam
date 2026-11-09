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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#7544 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#7545 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#7544, #init_arg#7545, G, S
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#7546 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#7547 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#7546, #init_arg#7547, G, S, level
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#7548 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#7549 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#7558 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#7548, #init_arg#7549, G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#7558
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
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_c146f554afc546199e3808bf6cc12636_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v4 .= false
        for v20 = 1:v10
            for v21 = 1:v11
                let v22 = v0[v21,v20]
                    if !isequal(v22,false)
                        v4[v21,v20] <<Finch.initwrite(false)>>= v22
                    end
                end
            end
        end
        v9 .= 0
        for v23 = 1:v12
            for v24 = 1:v13
                v1[v24,v23] := true
                v9[] += !isequal(true,false)
            end
        end
        v5[] := 1
        v6[] := true
        v7[] := finch_size(v4,0)
        v8[] := finch_size(v4,1)
        return v7,v8,v2,v4,v3,v5,v6,v1,v9
    end
end)

function kernel_c146f554afc546199e3808bf6cc12636(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_c146f554afc546199e3808bf6cc12636_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 3
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#7565 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#7566 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#7554_stored#7560, #G_T#7554, #G_stored#7557, #frontier#7541, #init_arg#7565, #init_arg#7566, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_3369daada61d47278ae744656f874db3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v1,v2,v3,v4,v10,v11,v5,v0,v6,v7,v8,v9
    end
end)

function kernel_3369daada61d47278ae744656f874db3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_3369daada61d47278ae744656f874db3_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 4
# arguments: #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#7567 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#7577 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#7578 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#7554_stored#7560, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_in_dense#7567, #init_arg#7577, #init_arg#7578, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_677210f0ed794198b87379b8ae3986f2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11[] := false
        v12[] := finch_size(v0,0)
        v13[] := finch_size(v0,1)
        return v1,v2,v3,v0,v4,v11,v12,v13,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_677210f0ed794198b87379b8ae3986f2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_677210f0ed794198b87379b8ae3986f2_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 5
# arguments: ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#7567 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_in_dense#7567, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_eafeaa5b1c844141b5ebadfb39af7b99_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_eafeaa5b1c844141b5ebadfb39af7b99(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_eafeaa5b1c844141b5ebadfb39af7b99_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#7558 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#7795 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#7558
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_8d0bfbba9b984b2a91d5803d79901b51_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0
        for v29 = 1:v13
            for v30 = 1:v14
                let v31 = v1[v30,v29]
                    v0[v30,v29] |= (v31 * v2[])
                    v12[] += Finch.and(v3[v30,v29],v31)
                end
            end
        end
        v11[] += -(v12[])
        for v32 = 1:v13
            for v33 = 1:v14
                v3[v33,v32] &= !(v1[v33,v32])
            end
        end
        return v4,v5,v6,v7,v8,v1,v9,v10,v0,v2,v3,v11
    end
end)

function kernel_8d0bfbba9b984b2a91d5803d79901b51(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_8d0bfbba9b984b2a91d5803d79901b51_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: #frontier_stored#7555 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#7556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#7559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#7561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#7562 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#7563 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #push_pull_condition#7563, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_376dbddd511747cabc5817cac4ca0e6d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1))
        v15[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v6,0),v5[]),1)) * max(min(min(v2[],v7[]),(finch_size(v8,1) / max(max(v2[],v7[]),1))),1))
        v16[] := (v14[] <= v15[])
        return v7,v9,v6,v4,v10,v8,v16,v3,v11,v12,v13,v1
    end
end)

function kernel_376dbddd511747cabc5817cac4ca0e6d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_376dbddd511747cabc5817cac4ca0e6d_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7541_est#7583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_use_dense#7581 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7581, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f32f641629fe42c781213a769d63e8b6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],finch_size(v1,1)),1)),(finch_size(v4,0) * finch_size(v4,1)))
        v13[] := (v12[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v4,v13,v6,v7,v8,v0,v2,v9,v10,v11,v1
    end
end)

function kernel_f32f641629fe42c781213a769d63e8b6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_f32f641629fe42c781213a769d63e8b6_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 9
# arguments: #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#7541_alt#7576_nnz_count#7580 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited, ###frontier#7541_alt#7576_nnz_count#7580
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_873cf8f5069d4475a17f00bcc227a251_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v10 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                let v30 = v0[v29,v28]
                    if !isequal(v30,false)
                        for v31 = 1:v15
                            v10[v31,v28] |= Finch.and(Finch.and(v30,v1[v31,v29]),v2[v31,v28])
                        end
                    end
                end
            end
        end
        v11 .= 0
        for v32 = 1:v12
            for v33 = 1:v15
                v11[] += !isequal(v10[v33,v32],false)
            end
        end
        return v3,v10,v4,v5,v6,v0,v1,v7,v8,v9,v2,v11
    end
end)

function kernel_873cf8f5069d4475a17f00bcc227a251(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_873cf8f5069d4475a17f00bcc227a251_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 10
# arguments: ###frontier#7541_alt#7576_stored#7584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#7541_alt#7576_stored#7585 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_use_dense#7581 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#7541_to_sparse#7586 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_to_sparse#7586, ##frontier#7541_use_dense#7581, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f6ecb4b88a7f4839a9f66c6a9ab94ade_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v3,v2,v14,v13,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_f6ecb4b88a7f4839a9f66c6a9ab94ade(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_f6ecb4b88a7f4839a9f66c6a9ab94ade_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_use_dense#7581 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7581, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_0ce4b634273b45ccbc76790903abb817_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                let v30 = v0[v29,v28]
                    if !isequal(v30,false)
                        v11[v29,v28] <<Finch.initwrite(false)>>= v30
                    end
                end
            end
        end
        return v1,v0,v2,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_0ce4b634273b45ccbc76790903abb817(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_0ce4b634273b45ccbc76790903abb817_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 12
# arguments: #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_use_dense#7581 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7581, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_55f68c7ce6c94cca95661288fd23d8e4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                let v30 = v0[v29,v28]
                    if !isequal(v30,false)
                        for v31 = 1:v15
                            let v32 = v2[v31,v28]
                                let v33 = v1[v31,v29]
                                    if !isequal(Finch.and(Finch.and(v30,v33),v32),false)
                                        v11[v31,v28] |= Finch.and(Finch.and(v30,v33),v32)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v11,v0,v1,v8,v9,v10,v2
    end
end)

function kernel_55f68c7ce6c94cca95661288fd23d8e4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_55f68c7ce6c94cca95661288fd23d8e4_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 13
# arguments: ##frontier#7541_use_dense#7581 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9e41fa469d91494d9c2afd02e5696e87_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_9e41fa469d91494d9c2afd02e5696e87(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_9e41fa469d91494d9c2afd02e5696e87_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 14
# arguments: #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7541_est#7589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_use_dense#7587 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7587, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e2d39c58e0cc4fe5aa3f401b7418334f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(min(finch_size(v0,1),v3[]),(finch_size(v0,1) / max(max(finch_size(v0,1),v3[]),1))),1)),(finch_size(v4,0) * finch_size(v4,1)))
        v13[] := (v12[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v4,v13,v2,v6,v7,v0,v8,v9,v10,v11,v1
    end
end)

function kernel_e2d39c58e0cc4fe5aa3f401b7418334f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_e2d39c58e0cc4fe5aa3f401b7418334f_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 15
# arguments: #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#7541_alt#7576_nnz_count#7580 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#8249 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited, ###frontier#7541_alt#7576_nnz_count#7580
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.ShortCircuitScalar{false, Bool}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_6c4f1ad82bbb499b8855a5db1bac9bab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v10 .= false
        v11 .= 0
        for v29 = 1:v13
            for v30 = 1:v15
                let v31 = v2[v30,v29]
                    if !isequal(v31,false)
                        v12 .= false
                        for v32 = 1:v14
                            v12[] |= Finch.and(Finch.and(v0[v32,v29],v1[v32,v30]),v31)
                        end
                        v10[v30,v29] |= v12[]
                        v11[] += !isequal(v12[],false)
                    end
                end
            end
        end
        return v3,v10,v1,v4,v5,v0,v6,v7,v8,v9,v2,v11
    end
end)

function kernel_6c4f1ad82bbb499b8855a5db1bac9bab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_6c4f1ad82bbb499b8855a5db1bac9bab_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 16
# arguments: ###frontier#7541_alt#7576_stored#7590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#7541_alt#7576_stored#7591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_use_dense#7587 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#7541_to_sparse#7592 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_to_sparse#7592, ##frontier#7541_use_dense#7587, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
# reuses kernel_f6ecb4b88a7f4839a9f66c6a9ab94ade

# block kernel 17
# arguments: ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_use_dense#7587 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7587, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
# reuses kernel_0ce4b634273b45ccbc76790903abb817

# block kernel 18
# arguments: #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_use_dense#7587 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#8295 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7587, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.ShortCircuitScalar{false, Bool}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_22d4cf59a2844ab089c79332435a43f1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= false
        for v29 = 1:v13
            for v30 = 1:v15
                let v31 = v2[v30,v29]
                    if !isequal(v31,false)
                        v12 .= false
                        for v32 = 1:v14
                            v12[] |= Finch.and(Finch.and(v0[v32,v29],v1[v32,v30]),v31)
                        end
                        if !isequal(v12[],false)
                            v11[v30,v29] |= v12[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v1,v6,v11,v0,v7,v8,v9,v10,v2
    end
end)

function kernel_22d4cf59a2844ab089c79332435a43f1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_22d4cf59a2844ab089c79332435a43f1_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 19
# arguments: ##frontier#7541_use_dense#7587 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
# reuses kernel_9e41fa469d91494d9c2afd02e5696e87

# block kernel 20
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#7558 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#7844 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#7558
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_3fc77ba14c7540039928aa02cdd9878f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0
        for v29 = 1:v13
            for v30 = 1:v14
                let v31 = v1[v30,v29]
                    v0[v30,v29] |= (v31 * v2[])
                    v12[] += Finch.and(v3[v30,v29],v31)
                end
            end
        end
        v11[] += -(v12[])
        for v32 = 1:v13
            for v33 = 1:v14
                v3[v33,v32] &= !(v1[v33,v32])
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v1,v0,v2,v3,v11
    end
end)

function kernel_3fc77ba14c7540039928aa02cdd9878f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_3fc77ba14c7540039928aa02cdd9878f_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: #frontier_stored#7555 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#7556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#7559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#7561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#7562 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#7563 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #push_pull_condition#7563, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0e62bbf887954e50a87eaa4145f9630d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1))
        v15[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v6,0),v5[]),1)) * max(min(min(v2[],v7[]),(finch_size(v8,1) / max(max(v2[],v7[]),1))),1))
        v16[] := (v14[] <= v15[])
        return v7,v9,v6,v4,v10,v11,v16,v3,v8,v12,v13,v1
    end
end)

function kernel_0e62bbf887954e50a87eaa4145f9630d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_0e62bbf887954e50a87eaa4145f9630d_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 22
# arguments: #frontier_stored#7594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#7595 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7596 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7541_est#7597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_use_dense#7593 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7593, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_87578a9129a44769b885b64edc859907_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],finch_size(v1,1)),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v15[] := (v14[] > (0.04 * (finch_size(v5,0) * finch_size(v5,1))))
        return v6,v5,v15,v7,v8,v9,v10,v3,v11,v12,v13,v1
    end
end)

function kernel_87578a9129a44769b885b64edc859907(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_87578a9129a44769b885b64edc859907_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 23
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#7541_alt#7576_nnz_count#7580 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited, ###frontier#7541_alt#7576_nnz_count#7580
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_0874f5ad09f84f0dbc29b94fe9ecdf3d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v10 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                let v30 = v0[v29,v28]
                    if !isequal(v30,false)
                        for v31 = 1:v15
                            v10[v31,v28] |= Finch.and(Finch.and(v30,v1[v31,v29]),v2[v31,v28])
                        end
                    end
                end
            end
        end
        v11 .= 0
        for v32 = 1:v12
            for v33 = 1:v15
                v11[] += !isequal(v10[v33,v32],false)
            end
        end
        return v3,v10,v4,v5,v6,v7,v1,v0,v8,v9,v2,v11
    end
end)

function kernel_0874f5ad09f84f0dbc29b94fe9ecdf3d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_0874f5ad09f84f0dbc29b94fe9ecdf3d_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 24
# arguments: ###frontier#7541_alt#7576_stored#7598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#7541_alt#7576_stored#7599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_use_dense#7593 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#7541_to_sparse#7600 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_to_sparse#7600, ##frontier#7541_use_dense#7593, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
# reuses kernel_f6ecb4b88a7f4839a9f66c6a9ab94ade

# block kernel 25
# arguments: ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_use_dense#7593 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7593, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
# reuses kernel_0ce4b634273b45ccbc76790903abb817

# block kernel 26
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_use_dense#7593 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7593, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_b92433a736fe4314bed3174cc7446ae7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                let v30 = v0[v29,v28]
                    if !isequal(v30,false)
                        for v31 = 1:v15
                            let v32 = v2[v31,v28]
                                let v33 = v1[v31,v29]
                                    if !isequal(Finch.and(Finch.and(v30,v33),v32),false)
                                        v11[v31,v28] |= Finch.and(Finch.and(v30,v33),v32)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v11,v8,v1,v0,v9,v10,v2
    end
end)

function kernel_b92433a736fe4314bed3174cc7446ae7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_b92433a736fe4314bed3174cc7446ae7_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 27
# arguments: ##frontier#7541_use_dense#7593 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
# reuses kernel_9e41fa469d91494d9c2afd02e5696e87

# block kernel 28
# arguments: #frontier_stored#7602 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#7603 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#7554_stored#7604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7541_est#7605 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_use_dense#7601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7601, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a249a51d1a654cc2ab4beeca282f766a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(min(v3[],v4[]),(finch_size(v5,1) / max(max(v3[],v4[]),1))),1)),(finch_size(v6,0) * finch_size(v6,1)))
        v15[] := (v14[] > (0.04 * (finch_size(v6,0) * finch_size(v6,1))))
        return v7,v6,v15,v2,v8,v9,v10,v11,v5,v12,v13,v1
    end
end)

function kernel_a249a51d1a654cc2ab4beeca282f766a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_a249a51d1a654cc2ab4beeca282f766a_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#7541_alt#7576_nnz_count#7580 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#8835 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited, ###frontier#7541_alt#7576_nnz_count#7580
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.ShortCircuitScalar{false, Bool}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_dab6c913fe8c4aaa94a605a0aee506b7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v10 .= false
        v11 .= 0
        for v29 = 1:v13
            for v30 = 1:v15
                let v31 = v2[v30,v29]
                    if !isequal(v31,false)
                        v12 .= false
                        for v32 = 1:v14
                            v12[] |= Finch.and(Finch.and(v0[Finch.follow(v32),v29],v1[v32,v30]),v31)
                        end
                        v10[v30,v29] |= v12[]
                        v11[] += !isequal(v12[],false)
                    end
                end
            end
        end
        return v3,v10,v1,v4,v5,v6,v7,v0,v8,v9,v2,v11
    end
end)

function kernel_dab6c913fe8c4aaa94a605a0aee506b7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_dab6c913fe8c4aaa94a605a0aee506b7_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 30
# arguments: ###frontier#7541_alt#7576_stored#7606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#7541_alt#7576_stored#7607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_use_dense#7601 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#7541_to_sparse#7608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_to_sparse#7608, ##frontier#7541_use_dense#7601, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
# reuses kernel_f6ecb4b88a7f4839a9f66c6a9ab94ade

# block kernel 31
# arguments: ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_use_dense#7601 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7601, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
# reuses kernel_0ce4b634273b45ccbc76790903abb817

# block kernel 32
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_use_dense#7601 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#8881 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_use_dense#7601, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.ShortCircuitScalar{false, Bool}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_5cb6f1c1fdba4aa9a9f1238a517f73ee_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= false
        for v29 = 1:v13
            for v30 = 1:v15
                let v31 = v2[v30,v29]
                    if !isequal(v31,false)
                        v12 .= false
                        for v32 = 1:v14
                            v12[] |= Finch.and(Finch.and(v0[Finch.follow(v32),v29],v1[v32,v30]),v31)
                        end
                        if !isequal(v12[],false)
                            v11[v30,v29] |= v12[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v1,v6,v11,v7,v8,v0,v9,v10,v2
    end
end)

function kernel_5cb6f1c1fdba4aa9a9f1238a517f73ee(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_5cb6f1c1fdba4aa9a9f1238a517f73ee_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 33
# arguments: ##frontier#7541_use_dense#7601 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited
# reuses kernel_9e41fa469d91494d9c2afd02e5696e87

# block kernel 34
# arguments: ##frontier#7541_stored#7570 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_stored#7571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#7572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#7569 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_use_dense#7569, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_19eeff31568640ff9fe2bbb480a2c48b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min((max(v0[],1) * max(v1[],1)),(finch_size(v2,0) * finch_size(v2,1)))
        v15[] := (v14[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v8,v2,v15,v9,v10,v11,v12,v13
    end
end)

function kernel_19eeff31568640ff9fe2bbb480a2c48b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_19eeff31568640ff9fe2bbb480a2c48b_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 35
# arguments: ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#7564_nnz_count#7568 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited, ##frontier_alt#7564_nnz_count#7568
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_74309b73907249dfa9117fd5edd7e50e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= false
        v12 .= 0
        for v29 = 1:v13
            for v30 = 1:v14
                let v31 = v0[v30,v29]
                    v11[v30,v29] <<Finch.initwrite(false)>>= v31
                    v12[] += !isequal(v31,false)
                end
            end
        end
        return v1,v0,v2,v3,v4,v5,v11,v6,v7,v8,v9,v10,v12
    end
end)

function kernel_74309b73907249dfa9117fd5edd7e50e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_74309b73907249dfa9117fd5edd7e50e_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 36
# arguments: ##frontier_alt#7564_stored#7573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#7564_stored#7574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#7569 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#7575 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_to_sparse#7575, #frontier_use_dense#7569, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_21b27c8fe99b45f8a68fae995ad19a83_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v3,v4,v5,v6,v7,v8,v2,v15,v14,v9,v10,v11,v12,v13
    end
end)

function kernel_21b27c8fe99b45f8a68fae995ad19a83(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_21b27c8fe99b45f8a68fae995ad19a83_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 37
# arguments: ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#7569 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_use_dense#7569, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_deadb782f01549f280baf3b434f31ce0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                let v31 = v0[v30,v29]
                    if !isequal(v31,false)
                        v12[v30,v29] <<Finch.initwrite(false)>>= v31
                    end
                end
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

function kernel_deadb782f01549f280baf3b434f31ce0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_deadb782f01549f280baf3b434f31ce0_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 38
# arguments: ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#7569 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_use_dense#7569, G, frontier, level, level_idx, unvisited
# reuses kernel_deadb782f01549f280baf3b434f31ce0

# block kernel 39
# arguments: ##frontier#7541_stored#7570 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_stored#7571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#7572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#7569 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_use_dense#7569, G, frontier, level, level_idx, unvisited
# reuses kernel_19eeff31568640ff9fe2bbb480a2c48b

# block kernel 40
# arguments: #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#7564_nnz_count#7568 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, G, frontier, level, level_idx, unvisited, ##frontier_alt#7564_nnz_count#7568
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_fa2f422fadf04731ad117d36f2ca67c1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= false
        v12 .= 0
        for v29 = 1:v13
            for v30 = 1:v14
                let v31 = v0[v30,v29]
                    v11[v30,v29] <<Finch.initwrite(false)>>= v31
                    v12[] += !isequal(v31,false)
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v11,v6,v7,v8,v9,v10,v12
    end
end)

function kernel_fa2f422fadf04731ad117d36f2ca67c1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_fa2f422fadf04731ad117d36f2ca67c1_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 41
# arguments: ##frontier_alt#7564_stored#7573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#7564_stored#7574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#7569 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#7575 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_to_sparse#7575, #frontier_use_dense#7569, G, frontier, level, level_idx, unvisited
# reuses kernel_21b27c8fe99b45f8a68fae995ad19a83

# block kernel 42
# arguments: #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#7569 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_use_dense#7569, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_debfe206bcc2457e82b08e560ef7b183_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                let v31 = v0[v30,v29]
                    if !isequal(v31,false)
                        v12[v30,v29] <<Finch.initwrite(false)>>= v31
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v12,v9,v10,v11
    end
end)

function kernel_debfe206bcc2457e82b08e560ef7b183(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_debfe206bcc2457e82b08e560ef7b183_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 43
# arguments: #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#7569 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_use_dense#7569, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_fbfced0ec18f4f789b58828b53001476_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                let v31 = v0[v30,v29]
                    if !isequal(v31,false)
                        v12[v30,v29] <<Finch.initwrite(false)>>= v31
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v12,v9,v10,v11
    end
end)

function kernel_fbfced0ec18f4f789b58828b53001476(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_fbfced0ec18f4f789b58828b53001476_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 44
# arguments: #frontier_use_dense#7569 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#7567 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_in_dense#7567, #frontier_use_dense#7569, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d333549b679e4827b2ee45743cc91ec0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v13,v0,v9,v10,v11,v1,v12
    end
end)

function kernel_d333549b679e4827b2ee45743cc91ec0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_d333549b679e4827b2ee45743cc91ec0_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 45
# arguments: ##frontier_alt#7564_stored#7610 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#7567 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_in_dense#7567, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f841a768474d459d9b98d743dda26a23_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v13
    end
end)

function kernel_f841a768474d459d9b98d743dda26a23(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_f841a768474d459d9b98d743dda26a23_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 46
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#7554_stored#7560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#7541_alt#7576 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#7541_in_dense#7579 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#7554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#7557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#7541 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#7564 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#7567 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#7554_stored#7560, ##frontier#7541_alt#7576, ##frontier#7541_in_dense#7579, #G_T#7554, #G_stored#7557, #frontier#7541, #frontier_alt#7564, #frontier_in_dense#7567, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_1115e5e8b5dd44bba70ac51b7129b734_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                v13[] |= v0[v31,v30]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v13,v12
    end
end)

function kernel_1115e5e8b5dd44bba70ac51b7129b734(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_1115e5e8b5dd44bba70ac51b7129b734_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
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
    local _init_arg_7544, _init_arg_7545, level, _init_arg_7546, _init_arg_7547, unvisited, _unvisited_nnz_count_7558, frontier, level_idx, nonempty, _init_arg_7548, _init_arg_7549, _frontier_7541, _G_T_7554, _G_stored_7557, __G_T_7554_stored_7560, _init_arg_7565, _init_arg_7566, _frontier_alt_7564, __frontier_alt_7564_nnz_count_7568, _frontier_in_dense_7567, _init_arg_7577, _init_arg_7578, __frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, __frontier_7541_in_dense_7579, _unvisited_nnz_delta_7795, _frontier_stored_7555, _frontier_stored_7556, _unvisited_stored_7559, _push_pull_cost_7561, _push_pull_cost_7562, _push_pull_condition_7563, _G_stored_7582, __frontier_7541_est_7583, __frontier_7541_use_dense_7581, ___frontier_7541_alt_7576_stored_7584, ___frontier_7541_alt_7576_stored_7585, __frontier_7541_to_sparse_7586, __G_T_7554_stored_7588, __frontier_7541_est_7589, __frontier_7541_use_dense_7587, _short_circuit_8249, ___frontier_7541_alt_7576_stored_7590, ___frontier_7541_alt_7576_stored_7591, __frontier_7541_to_sparse_7592, _short_circuit_8295, _unvisited_nnz_delta_7844, _frontier_stored_7594, _frontier_stored_7595, _G_stored_7596, __frontier_7541_est_7597, __frontier_7541_use_dense_7593, ___frontier_7541_alt_7576_stored_7598, ___frontier_7541_alt_7576_stored_7599, __frontier_7541_to_sparse_7600, _frontier_stored_7602, _frontier_stored_7603, __G_T_7554_stored_7604, __frontier_7541_est_7605, __frontier_7541_use_dense_7601, _short_circuit_8835, ___frontier_7541_alt_7576_stored_7606, ___frontier_7541_alt_7576_stored_7607, __frontier_7541_to_sparse_7608, _short_circuit_8881, __frontier_7541_stored_7570, __frontier_7541_stored_7571, _frontier_est_7572, _frontier_use_dense_7569, __frontier_alt_7564_stored_7573, __frontier_alt_7564_stored_7574, _frontier_to_sparse_7575, __frontier_alt_7564_stored_7610
    glam_args = (G, S, )
    _init_arg_7544 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_7545 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_7544, _init_arg_7545, G, S, ) = kernel_12c43e0ab8cd4f56ad81a19ac64c62be(S, G, _init_arg_7544, _init_arg_7545)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_7544[]) * Int(_init_arg_7545[]))), Int(_init_arg_7545[])), Int(_init_arg_7544[])))
    _init_arg_7544 = glam_release!(_init_arg_7544, glam_args)
    _init_arg_7545 = glam_release!(_init_arg_7545, glam_args)
    _init_arg_7546 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_7547 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_7546, _init_arg_7547, G, S, level, ) = kernel_96a1859e81db4e25954cf6de3684623f(S, G, level, _init_arg_7546, _init_arg_7547)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_7546[]) * Int(_init_arg_7547[]))), Int(_init_arg_7547[])), Int(_init_arg_7546[])))
    _init_arg_7546 = glam_release!(_init_arg_7546, glam_args)
    _init_arg_7547 = glam_release!(_init_arg_7547, glam_args)
    _unvisited_nnz_count_7558 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_7558 = glam_release!(_unvisited_nnz_count_7558, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_7548 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_7549 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _unvisited_nnz_count_7558 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_7548, _init_arg_7549, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_7558, ) = kernel_c146f554afc546199e3808bf6cc12636(S, unvisited, G, level, frontier, level_idx, nonempty, _init_arg_7548, _init_arg_7549, _unvisited_nnz_count_7558, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _frontier_7541 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_7548[]) * Int(_init_arg_7549[]))), Int(_init_arg_7549[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_7548[]) + 1)), zeros(Bool, Int(_init_arg_7548[]) * Int(_init_arg_7549[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_7548[])))
    _init_arg_7548 = glam_release!(_init_arg_7548, glam_args)
    _init_arg_7549 = glam_release!(_init_arg_7549, glam_args)
    _G_T_7554 = glam_transpose(G, (1, 0,))
    _G_stored_7557 = glam_dimension_size(G, 1)
    __G_T_7554_stored_7560 = glam_dimension_size(_G_T_7554, 1)
    _init_arg_7565 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_7566 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_7541, _init_arg_7565, _init_arg_7566, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_3369daada61d47278ae744656f874db3(frontier, __G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_7541, G, level, level_idx, nonempty, unvisited, _init_arg_7565, _init_arg_7566)
    _frontier_alt_7564 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_7565[]) * Int(_init_arg_7566[]))), Int(_init_arg_7566[])), Int(_init_arg_7565[])))
    _init_arg_7565 = glam_release!(_init_arg_7565, glam_args)
    _init_arg_7566 = glam_release!(_init_arg_7566, glam_args)
    __frontier_alt_7564_nnz_count_7568 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_7567 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_7577 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_7578 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_in_dense_7567, _init_arg_7577, _init_arg_7578, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_677210f0ed794198b87379b8ae3986f2(_frontier_7541, __G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_alt_7564, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_7567, _init_arg_7577, _init_arg_7578)
    __frontier_7541_alt_7576 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_7577[]) * Int(_init_arg_7578[]))), Int(_init_arg_7578[])), Int(_init_arg_7577[])))
    _init_arg_7577 = glam_release!(_init_arg_7577, glam_args)
    _init_arg_7578 = glam_release!(_init_arg_7578, glam_args)
    ___frontier_7541_alt_7576_nnz_count_7580 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_7541_in_dense_7579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_in_dense_7567, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_eafeaa5b1c844141b5ebadfb39af7b99(__G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_in_dense_7567, G, frontier, level, level_idx, nonempty, unvisited, __frontier_7541_in_dense_7579)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_7541_in_dense_7579 = glam_release!(__frontier_7541_in_dense_7579, glam_args)
        if _frontier_in_dense_7567[]
            _frontier_in_dense_7567 = glam_release!(_frontier_in_dense_7567, glam_args)
            _unvisited_nnz_delta_7795 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_7558, ) = kernel_8d0bfbba9b984b2a91d5803d79901b51(level, _frontier_alt_7564, level_idx, unvisited, __G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, G, frontier, _unvisited_nnz_count_7558, _unvisited_nnz_delta_7795, finch_size(level, 0), finch_size(level, 1))
            _unvisited_nnz_delta_7795 = glam_release!(_unvisited_nnz_delta_7795, glam_args)
            _frontier_stored_7555 = glam_nnz(_frontier_alt_7564, __frontier_alt_7564_nnz_count_7568, 0)
            _frontier_stored_7556 = glam_nnz(_frontier_alt_7564, __frontier_alt_7564_nnz_count_7568, 1)
            _unvisited_stored_7559 = glam_nnz(unvisited, _unvisited_nnz_count_7558, 1)
            _push_pull_cost_7561 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_7562 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_7563 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _push_pull_condition_7563, G, frontier, level, level_idx, unvisited, ) = kernel_376dbddd511747cabc5817cac4ca0e6d(_frontier_stored_7555, unvisited, _frontier_stored_7556, G, _G_stored_7557, _unvisited_stored_7559, _G_T_7554, __G_T_7554_stored_7560, _frontier_alt_7564, __frontier_7541_alt_7576, _frontier_7541, frontier, level, level_idx, _push_pull_cost_7561, _push_pull_cost_7562, _push_pull_condition_7563)
            _frontier_stored_7555 = glam_release!(_frontier_stored_7555, glam_args)
            _frontier_stored_7556 = glam_release!(_frontier_stored_7556, glam_args)
            _push_pull_cost_7561 = glam_release!(_push_pull_cost_7561, glam_args)
            _push_pull_cost_7562 = glam_release!(_push_pull_cost_7562, glam_args)
            _unvisited_stored_7559 = glam_release!(_unvisited_stored_7559, glam_args)
            if _push_pull_condition_7563[]
                _push_pull_condition_7563 = glam_release!(_push_pull_condition_7563, glam_args)
                _G_stored_7582 = glam_dimension_size(G, 1)
                __frontier_7541_est_7583 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_7541_use_dense_7581 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7581, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_f32f641629fe42c781213a769d63e8b6(_frontier_alt_7564, unvisited, G, _G_stored_7582, __frontier_7541_alt_7576, __G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_7541, frontier, level, level_idx, __frontier_7541_est_7583, __frontier_7541_use_dense_7581)
                __frontier_7541_est_7583 = glam_release!(__frontier_7541_est_7583, glam_args)
                _G_stored_7582 = glam_release!(_G_stored_7582, glam_args)
                if __frontier_7541_use_dense_7581[]
                    ___frontier_7541_alt_7576_nnz_count_7580 = glam_release!(___frontier_7541_alt_7576_nnz_count_7580, glam_args)
                    __frontier_7541_alt_7576 = glam_release!(__frontier_7541_alt_7576, glam_args)
                    __frontier_7541_alt_7576 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_7564, 0), finch_size(G, 1), ))
                    ___frontier_7541_alt_7576_nnz_count_7580 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ___frontier_7541_alt_7576_nnz_count_7580, ) = kernel_873cf8f5069d4475a17f00bcc227a251(_frontier_alt_7564, G, unvisited, __G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_7541, frontier, level, level_idx, __frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, finch_size(_frontier_alt_7564, 0), finch_size(_frontier_alt_7564, 1), finch_size(G, 1))
                    __frontier_7541_use_dense_7581 = glam_release!(__frontier_7541_use_dense_7581, glam_args)
                    ___frontier_7541_alt_7576_stored_7584 = glam_nnz(__frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, 0)
                    ___frontier_7541_alt_7576_stored_7585 = glam_nnz(__frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, 1)
                    __frontier_7541_use_dense_7581 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_7541_to_sparse_7586 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_to_sparse_7586, __frontier_7541_use_dense_7581, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_f6ecb4b88a7f4839a9f66c6a9ab94ade(___frontier_7541_alt_7576_stored_7584, ___frontier_7541_alt_7576_stored_7585, __frontier_7541_alt_7576, __G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, __frontier_7541_use_dense_7581, __frontier_7541_to_sparse_7586)
                    ___frontier_7541_alt_7576_stored_7584 = glam_release!(___frontier_7541_alt_7576_stored_7584, glam_args)
                    ___frontier_7541_alt_7576_stored_7585 = glam_release!(___frontier_7541_alt_7576_stored_7585, glam_args)
                    if __frontier_7541_to_sparse_7586[]
                        __frontier_7541_to_sparse_7586 = glam_release!(__frontier_7541_to_sparse_7586, glam_args)
                        _frontier_7541 = glam_release!(_frontier_7541, glam_args)
                        _frontier_7541 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1), ))
                        (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7581, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_0ce4b634273b45ccbc76790903abb817(__frontier_7541_alt_7576, __G_T_7554_stored_7560, __frontier_7541_use_dense_7581, _G_T_7554, _G_stored_7557, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, _frontier_7541, finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1))
                    else
                        __frontier_7541_to_sparse_7586 = glam_release!(__frontier_7541_to_sparse_7586, glam_args)
                    end
                else
                    _frontier_7541 = glam_release!(_frontier_7541, glam_args)
                    _frontier_7541 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_7564, 0), finch_size(G, 1), ))
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7581, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_55f68c7ce6c94cca95661288fd23d8e4(_frontier_alt_7564, G, unvisited, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7581, _G_T_7554, _G_stored_7557, frontier, level, level_idx, _frontier_7541, finch_size(_frontier_alt_7564, 0), finch_size(_frontier_alt_7564, 1), finch_size(G, 1))
                end
                __frontier_7541_in_dense_7579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_9e41fa469d91494d9c2afd02e5696e87(__frontier_7541_use_dense_7581, __G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, __frontier_7541_in_dense_7579)
                __frontier_7541_use_dense_7581 = glam_release!(__frontier_7541_use_dense_7581, glam_args)
            else
                _push_pull_condition_7563 = glam_release!(_push_pull_condition_7563, glam_args)
                __G_T_7554_stored_7588 = glam_dimension_size(_G_T_7554, 1)
                __frontier_7541_est_7589 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_7541_use_dense_7587 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7587, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_e2d39c58e0cc4fe5aa3f401b7418334f(_frontier_alt_7564, unvisited, _G_T_7554, __G_T_7554_stored_7588, __frontier_7541_alt_7576, __G_T_7554_stored_7560, _G_stored_7557, _frontier_7541, G, frontier, level, level_idx, __frontier_7541_est_7589, __frontier_7541_use_dense_7587)
                __G_T_7554_stored_7588 = glam_release!(__G_T_7554_stored_7588, glam_args)
                __frontier_7541_est_7589 = glam_release!(__frontier_7541_est_7589, glam_args)
                if __frontier_7541_use_dense_7587[]
                    ___frontier_7541_alt_7576_nnz_count_7580 = glam_release!(___frontier_7541_alt_7576_nnz_count_7580, glam_args)
                    __frontier_7541_alt_7576 = glam_release!(__frontier_7541_alt_7576, glam_args)
                    __frontier_7541_alt_7576 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_7564, 0), finch_size(_G_T_7554, 0), ))
                    ___frontier_7541_alt_7576_nnz_count_7580 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _short_circuit_8249 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ___frontier_7541_alt_7576_nnz_count_7580, ) = kernel_6c4f1ad82bbb499b8855a5db1bac9bab(_frontier_alt_7564, _G_T_7554, unvisited, __G_T_7554_stored_7560, _G_stored_7557, _frontier_7541, G, frontier, level, level_idx, __frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, _short_circuit_8249, finch_size(_frontier_alt_7564, 0), finch_size(_frontier_alt_7564, 1), finch_size(_G_T_7554, 0))
                    __frontier_7541_use_dense_7587 = glam_release!(__frontier_7541_use_dense_7587, glam_args)
                    _short_circuit_8249 = glam_release!(_short_circuit_8249, glam_args)
                    ___frontier_7541_alt_7576_stored_7590 = glam_nnz(__frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, 0)
                    ___frontier_7541_alt_7576_stored_7591 = glam_nnz(__frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, 1)
                    __frontier_7541_use_dense_7587 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_7541_to_sparse_7592 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_to_sparse_7592, __frontier_7541_use_dense_7587, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_f6ecb4b88a7f4839a9f66c6a9ab94ade(___frontier_7541_alt_7576_stored_7590, ___frontier_7541_alt_7576_stored_7591, __frontier_7541_alt_7576, __G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, __frontier_7541_use_dense_7587, __frontier_7541_to_sparse_7592)
                    ___frontier_7541_alt_7576_stored_7590 = glam_release!(___frontier_7541_alt_7576_stored_7590, glam_args)
                    ___frontier_7541_alt_7576_stored_7591 = glam_release!(___frontier_7541_alt_7576_stored_7591, glam_args)
                    if __frontier_7541_to_sparse_7592[]
                        __frontier_7541_to_sparse_7592 = glam_release!(__frontier_7541_to_sparse_7592, glam_args)
                        _frontier_7541 = glam_release!(_frontier_7541, glam_args)
                        _frontier_7541 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1), ))
                        (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7587, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_0ce4b634273b45ccbc76790903abb817(__frontier_7541_alt_7576, __G_T_7554_stored_7560, __frontier_7541_use_dense_7587, _G_T_7554, _G_stored_7557, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, _frontier_7541, finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1))
                    else
                        __frontier_7541_to_sparse_7592 = glam_release!(__frontier_7541_to_sparse_7592, glam_args)
                    end
                else
                    _frontier_7541 = glam_release!(_frontier_7541, glam_args)
                    _frontier_7541 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_7564, 0), finch_size(_G_T_7554, 0), ))
                    _short_circuit_8295 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7587, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_22d4cf59a2844ab089c79332435a43f1(_frontier_alt_7564, _G_T_7554, unvisited, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7587, _G_stored_7557, G, frontier, level, level_idx, _frontier_7541, _short_circuit_8295, finch_size(_frontier_alt_7564, 0), finch_size(_frontier_alt_7564, 1), finch_size(_G_T_7554, 0))
                    _short_circuit_8295 = glam_release!(_short_circuit_8295, glam_args)
                end
                __frontier_7541_in_dense_7579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_9e41fa469d91494d9c2afd02e5696e87(__frontier_7541_use_dense_7587, __G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, __frontier_7541_in_dense_7579)
                __frontier_7541_use_dense_7587 = glam_release!(__frontier_7541_use_dense_7587, glam_args)
            end
        else
            _frontier_in_dense_7567 = glam_release!(_frontier_in_dense_7567, glam_args)
            _unvisited_nnz_delta_7844 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_7558, ) = kernel_3fc77ba14c7540039928aa02cdd9878f(level, frontier, level_idx, unvisited, __G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, _unvisited_nnz_count_7558, _unvisited_nnz_delta_7844, finch_size(level, 0), finch_size(level, 1))
            _unvisited_nnz_delta_7844 = glam_release!(_unvisited_nnz_delta_7844, glam_args)
            _frontier_stored_7555 = glam_dimension_size(frontier, 0)
            _frontier_stored_7556 = glam_dimension_size(frontier, 1)
            _unvisited_stored_7559 = glam_nnz(unvisited, _unvisited_nnz_count_7558, 1)
            _push_pull_cost_7561 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_7562 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_7563 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _push_pull_condition_7563, G, frontier, level, level_idx, unvisited, ) = kernel_0e62bbf887954e50a87eaa4145f9630d(_frontier_stored_7555, unvisited, _frontier_stored_7556, G, _G_stored_7557, _unvisited_stored_7559, _G_T_7554, __G_T_7554_stored_7560, frontier, __frontier_7541_alt_7576, _frontier_7541, _frontier_alt_7564, level, level_idx, _push_pull_cost_7561, _push_pull_cost_7562, _push_pull_condition_7563)
            _frontier_stored_7555 = glam_release!(_frontier_stored_7555, glam_args)
            _frontier_stored_7556 = glam_release!(_frontier_stored_7556, glam_args)
            _push_pull_cost_7561 = glam_release!(_push_pull_cost_7561, glam_args)
            _push_pull_cost_7562 = glam_release!(_push_pull_cost_7562, glam_args)
            _unvisited_stored_7559 = glam_release!(_unvisited_stored_7559, glam_args)
            if _push_pull_condition_7563[]
                _push_pull_condition_7563 = glam_release!(_push_pull_condition_7563, glam_args)
                _frontier_stored_7594 = glam_dimension_size(frontier, 0)
                _frontier_stored_7595 = glam_dimension_size(frontier, 1)
                _G_stored_7596 = glam_dimension_size(G, 1)
                __frontier_7541_est_7597 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_7541_use_dense_7593 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7593, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_87578a9129a44769b885b64edc859907(_frontier_stored_7594, unvisited, _frontier_stored_7595, G, _G_stored_7596, __frontier_7541_alt_7576, __G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, frontier, level, level_idx, __frontier_7541_est_7597, __frontier_7541_use_dense_7593)
                __frontier_7541_est_7597 = glam_release!(__frontier_7541_est_7597, glam_args)
                _G_stored_7596 = glam_release!(_G_stored_7596, glam_args)
                _frontier_stored_7594 = glam_release!(_frontier_stored_7594, glam_args)
                _frontier_stored_7595 = glam_release!(_frontier_stored_7595, glam_args)
                if __frontier_7541_use_dense_7593[]
                    ___frontier_7541_alt_7576_nnz_count_7580 = glam_release!(___frontier_7541_alt_7576_nnz_count_7580, glam_args)
                    __frontier_7541_alt_7576 = glam_release!(__frontier_7541_alt_7576, glam_args)
                    __frontier_7541_alt_7576 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_7541_alt_7576_nnz_count_7580 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ___frontier_7541_alt_7576_nnz_count_7580, ) = kernel_0874f5ad09f84f0dbc29b94fe9ecdf3d(frontier, G, unvisited, __G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, level, level_idx, __frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_7541_use_dense_7593 = glam_release!(__frontier_7541_use_dense_7593, glam_args)
                    ___frontier_7541_alt_7576_stored_7598 = glam_nnz(__frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, 0)
                    ___frontier_7541_alt_7576_stored_7599 = glam_nnz(__frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, 1)
                    __frontier_7541_use_dense_7593 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_7541_to_sparse_7600 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_to_sparse_7600, __frontier_7541_use_dense_7593, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_f6ecb4b88a7f4839a9f66c6a9ab94ade(___frontier_7541_alt_7576_stored_7598, ___frontier_7541_alt_7576_stored_7599, __frontier_7541_alt_7576, __G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, __frontier_7541_use_dense_7593, __frontier_7541_to_sparse_7600)
                    ___frontier_7541_alt_7576_stored_7598 = glam_release!(___frontier_7541_alt_7576_stored_7598, glam_args)
                    ___frontier_7541_alt_7576_stored_7599 = glam_release!(___frontier_7541_alt_7576_stored_7599, glam_args)
                    if __frontier_7541_to_sparse_7600[]
                        __frontier_7541_to_sparse_7600 = glam_release!(__frontier_7541_to_sparse_7600, glam_args)
                        _frontier_7541 = glam_release!(_frontier_7541, glam_args)
                        _frontier_7541 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1), ))
                        (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7593, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_0ce4b634273b45ccbc76790903abb817(__frontier_7541_alt_7576, __G_T_7554_stored_7560, __frontier_7541_use_dense_7593, _G_T_7554, _G_stored_7557, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, _frontier_7541, finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1))
                    else
                        __frontier_7541_to_sparse_7600 = glam_release!(__frontier_7541_to_sparse_7600, glam_args)
                    end
                else
                    _frontier_7541 = glam_release!(_frontier_7541, glam_args)
                    _frontier_7541 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7593, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_b92433a736fe4314bed3174cc7446ae7(frontier, G, unvisited, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7593, _G_T_7554, _G_stored_7557, _frontier_alt_7564, level, level_idx, _frontier_7541, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_7541_in_dense_7579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_9e41fa469d91494d9c2afd02e5696e87(__frontier_7541_use_dense_7593, __G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, __frontier_7541_in_dense_7579)
                __frontier_7541_use_dense_7593 = glam_release!(__frontier_7541_use_dense_7593, glam_args)
            else
                _push_pull_condition_7563 = glam_release!(_push_pull_condition_7563, glam_args)
                _frontier_stored_7602 = glam_dimension_size(frontier, 0)
                _frontier_stored_7603 = glam_dimension_size(frontier, 1)
                __G_T_7554_stored_7604 = glam_dimension_size(_G_T_7554, 1)
                __frontier_7541_est_7605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_7541_use_dense_7601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7601, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_a249a51d1a654cc2ab4beeca282f766a(_frontier_stored_7602, unvisited, _G_T_7554, _frontier_stored_7603, __G_T_7554_stored_7604, frontier, __frontier_7541_alt_7576, __G_T_7554_stored_7560, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, level, level_idx, __frontier_7541_est_7605, __frontier_7541_use_dense_7601)
                __G_T_7554_stored_7604 = glam_release!(__G_T_7554_stored_7604, glam_args)
                __frontier_7541_est_7605 = glam_release!(__frontier_7541_est_7605, glam_args)
                _frontier_stored_7602 = glam_release!(_frontier_stored_7602, glam_args)
                _frontier_stored_7603 = glam_release!(_frontier_stored_7603, glam_args)
                if __frontier_7541_use_dense_7601[]
                    ___frontier_7541_alt_7576_nnz_count_7580 = glam_release!(___frontier_7541_alt_7576_nnz_count_7580, glam_args)
                    __frontier_7541_alt_7576 = glam_release!(__frontier_7541_alt_7576, glam_args)
                    __frontier_7541_alt_7576 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(_G_T_7554, 0), ))
                    ___frontier_7541_alt_7576_nnz_count_7580 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _short_circuit_8835 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ___frontier_7541_alt_7576_nnz_count_7580, ) = kernel_dab6c913fe8c4aaa94a605a0aee506b7(frontier, _G_T_7554, unvisited, __G_T_7554_stored_7560, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, level, level_idx, __frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, _short_circuit_8835, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_7554, 0))
                    __frontier_7541_use_dense_7601 = glam_release!(__frontier_7541_use_dense_7601, glam_args)
                    _short_circuit_8835 = glam_release!(_short_circuit_8835, glam_args)
                    ___frontier_7541_alt_7576_stored_7606 = glam_nnz(__frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, 0)
                    ___frontier_7541_alt_7576_stored_7607 = glam_nnz(__frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, 1)
                    __frontier_7541_use_dense_7601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_7541_to_sparse_7608 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_to_sparse_7608, __frontier_7541_use_dense_7601, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_f6ecb4b88a7f4839a9f66c6a9ab94ade(___frontier_7541_alt_7576_stored_7606, ___frontier_7541_alt_7576_stored_7607, __frontier_7541_alt_7576, __G_T_7554_stored_7560, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, __frontier_7541_use_dense_7601, __frontier_7541_to_sparse_7608)
                    ___frontier_7541_alt_7576_stored_7606 = glam_release!(___frontier_7541_alt_7576_stored_7606, glam_args)
                    ___frontier_7541_alt_7576_stored_7607 = glam_release!(___frontier_7541_alt_7576_stored_7607, glam_args)
                    if __frontier_7541_to_sparse_7608[]
                        __frontier_7541_to_sparse_7608 = glam_release!(__frontier_7541_to_sparse_7608, glam_args)
                        _frontier_7541 = glam_release!(_frontier_7541, glam_args)
                        _frontier_7541 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1), ))
                        (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7601, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_0ce4b634273b45ccbc76790903abb817(__frontier_7541_alt_7576, __G_T_7554_stored_7560, __frontier_7541_use_dense_7601, _G_T_7554, _G_stored_7557, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, _frontier_7541, finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1))
                    else
                        __frontier_7541_to_sparse_7608 = glam_release!(__frontier_7541_to_sparse_7608, glam_args)
                    end
                else
                    _frontier_7541 = glam_release!(_frontier_7541, glam_args)
                    _frontier_7541 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_7554, 0), ))
                    _short_circuit_8881 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7601, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_5cb6f1c1fdba4aa9a9f1238a517f73ee(frontier, _G_T_7554, unvisited, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_use_dense_7601, _G_stored_7557, _frontier_alt_7564, G, level, level_idx, _frontier_7541, _short_circuit_8881, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_7554, 0))
                    _short_circuit_8881 = glam_release!(_short_circuit_8881, glam_args)
                end
                __frontier_7541_in_dense_7579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, ) = kernel_9e41fa469d91494d9c2afd02e5696e87(__frontier_7541_use_dense_7601, __G_T_7554_stored_7560, __frontier_7541_alt_7576, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, __frontier_7541_in_dense_7579)
                __frontier_7541_use_dense_7601 = glam_release!(__frontier_7541_use_dense_7601, glam_args)
            end
        end
        if __frontier_7541_in_dense_7579[]
            __frontier_7541_stored_7570 = glam_nnz(__frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, 0)
            __frontier_7541_stored_7571 = glam_nnz(__frontier_7541_alt_7576, ___frontier_7541_alt_7576_nnz_count_7580, 1)
            _frontier_est_7572 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_7569 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_use_dense_7569, G, frontier, level, level_idx, unvisited, ) = kernel_19eeff31568640ff9fe2bbb480a2c48b(__frontier_7541_stored_7570, __frontier_7541_stored_7571, _frontier_alt_7564, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, G, frontier, level, level_idx, unvisited, _frontier_est_7572, _frontier_use_dense_7569)
            __frontier_7541_stored_7570 = glam_release!(__frontier_7541_stored_7570, glam_args)
            __frontier_7541_stored_7571 = glam_release!(__frontier_7541_stored_7571, glam_args)
            _frontier_est_7572 = glam_release!(_frontier_est_7572, glam_args)
            if _frontier_use_dense_7569[]
                __frontier_alt_7564_nnz_count_7568 = glam_release!(__frontier_alt_7564_nnz_count_7568, glam_args)
                _frontier_alt_7564 = glam_release!(_frontier_alt_7564, glam_args)
                _frontier_alt_7564 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1), ))
                __frontier_alt_7564_nnz_count_7568 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, __frontier_alt_7564_nnz_count_7568, ) = kernel_74309b73907249dfa9117fd5edd7e50e(__frontier_7541_alt_7576, __G_T_7554_stored_7560, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, G, frontier, level, level_idx, unvisited, _frontier_alt_7564, __frontier_alt_7564_nnz_count_7568, finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1))
                _frontier_use_dense_7569 = glam_release!(_frontier_use_dense_7569, glam_args)
                __frontier_alt_7564_stored_7573 = glam_nnz(_frontier_alt_7564, __frontier_alt_7564_nnz_count_7568, 0)
                __frontier_alt_7564_stored_7574 = glam_nnz(_frontier_alt_7564, __frontier_alt_7564_nnz_count_7568, 1)
                _frontier_use_dense_7569 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_7575 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_to_sparse_7575, _frontier_use_dense_7569, G, frontier, level, level_idx, unvisited, ) = kernel_21b27c8fe99b45f8a68fae995ad19a83(__frontier_alt_7564_stored_7573, __frontier_alt_7564_stored_7574, _frontier_alt_7564, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, G, frontier, level, level_idx, unvisited, _frontier_use_dense_7569, _frontier_to_sparse_7575)
                __frontier_alt_7564_stored_7573 = glam_release!(__frontier_alt_7564_stored_7573, glam_args)
                __frontier_alt_7564_stored_7574 = glam_release!(__frontier_alt_7564_stored_7574, glam_args)
                if _frontier_to_sparse_7575[]
                    _frontier_to_sparse_7575 = glam_release!(_frontier_to_sparse_7575, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1), ))
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_use_dense_7569, G, frontier, level, level_idx, unvisited, ) = kernel_deadb782f01549f280baf3b434f31ce0(__frontier_7541_alt_7576, __G_T_7554_stored_7560, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_use_dense_7569, G, level, level_idx, unvisited, frontier, finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1))
                else
                    _frontier_to_sparse_7575 = glam_release!(_frontier_to_sparse_7575, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1), ))
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_use_dense_7569, G, frontier, level, level_idx, unvisited, ) = kernel_deadb782f01549f280baf3b434f31ce0(__frontier_7541_alt_7576, __G_T_7554_stored_7560, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_use_dense_7569, G, level, level_idx, unvisited, frontier, finch_size(__frontier_7541_alt_7576, 0), finch_size(__frontier_7541_alt_7576, 1))
            end
        else
            __frontier_7541_stored_7570 = glam_dimension_size(_frontier_7541, 0)
            __frontier_7541_stored_7571 = glam_dimension_size(_frontier_7541, 1)
            _frontier_est_7572 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_7569 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_use_dense_7569, G, frontier, level, level_idx, unvisited, ) = kernel_19eeff31568640ff9fe2bbb480a2c48b(__frontier_7541_stored_7570, __frontier_7541_stored_7571, _frontier_alt_7564, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, G, frontier, level, level_idx, unvisited, _frontier_est_7572, _frontier_use_dense_7569)
            __frontier_7541_stored_7570 = glam_release!(__frontier_7541_stored_7570, glam_args)
            __frontier_7541_stored_7571 = glam_release!(__frontier_7541_stored_7571, glam_args)
            _frontier_est_7572 = glam_release!(_frontier_est_7572, glam_args)
            if _frontier_use_dense_7569[]
                __frontier_alt_7564_nnz_count_7568 = glam_release!(__frontier_alt_7564_nnz_count_7568, glam_args)
                _frontier_alt_7564 = glam_release!(_frontier_alt_7564, glam_args)
                _frontier_alt_7564 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_7541, 0), finch_size(_frontier_7541, 1), ))
                __frontier_alt_7564_nnz_count_7568 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, level_idx, unvisited, __frontier_alt_7564_nnz_count_7568, ) = kernel_fa2f422fadf04731ad117d36f2ca67c1(_frontier_7541, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, G, frontier, level, level_idx, unvisited, _frontier_alt_7564, __frontier_alt_7564_nnz_count_7568, finch_size(_frontier_7541, 0), finch_size(_frontier_7541, 1))
                _frontier_use_dense_7569 = glam_release!(_frontier_use_dense_7569, glam_args)
                __frontier_alt_7564_stored_7573 = glam_nnz(_frontier_alt_7564, __frontier_alt_7564_nnz_count_7568, 0)
                __frontier_alt_7564_stored_7574 = glam_nnz(_frontier_alt_7564, __frontier_alt_7564_nnz_count_7568, 1)
                _frontier_use_dense_7569 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_7575 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_to_sparse_7575, _frontier_use_dense_7569, G, frontier, level, level_idx, unvisited, ) = kernel_21b27c8fe99b45f8a68fae995ad19a83(__frontier_alt_7564_stored_7573, __frontier_alt_7564_stored_7574, _frontier_alt_7564, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, G, frontier, level, level_idx, unvisited, _frontier_use_dense_7569, _frontier_to_sparse_7575)
                __frontier_alt_7564_stored_7573 = glam_release!(__frontier_alt_7564_stored_7573, glam_args)
                __frontier_alt_7564_stored_7574 = glam_release!(__frontier_alt_7564_stored_7574, glam_args)
                if _frontier_to_sparse_7575[]
                    _frontier_to_sparse_7575 = glam_release!(_frontier_to_sparse_7575, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_7564, 0), finch_size(_frontier_alt_7564, 1), ))
                    (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_use_dense_7569, G, frontier, level, level_idx, unvisited, ) = kernel_debfe206bcc2457e82b08e560ef7b183(_frontier_alt_7564, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_use_dense_7569, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_7564, 0), finch_size(_frontier_alt_7564, 1))
                else
                    _frontier_to_sparse_7575 = glam_release!(_frontier_to_sparse_7575, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_7541, 0), finch_size(_frontier_7541, 1), ))
                (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_use_dense_7569, G, frontier, level, level_idx, unvisited, ) = kernel_fbfced0ec18f4f789b58828b53001476(_frontier_7541, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_alt_7564, _frontier_use_dense_7569, G, level, level_idx, unvisited, frontier, finch_size(_frontier_7541, 0), finch_size(_frontier_7541, 1))
            end
        end
        _frontier_in_dense_7567 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_in_dense_7567, _frontier_use_dense_7569, G, frontier, level, level_idx, unvisited, ) = kernel_d333549b679e4827b2ee45743cc91ec0(_frontier_use_dense_7569, level_idx, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, G, frontier, level, unvisited, _frontier_in_dense_7567)
        if _frontier_use_dense_7569[]
            _frontier_use_dense_7569 = glam_release!(_frontier_use_dense_7569, glam_args)
            __frontier_alt_7564_stored_7610 = glam_nnz(_frontier_alt_7564, __frontier_alt_7564_nnz_count_7568, 1)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_in_dense_7567, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_f841a768474d459d9b98d743dda26a23(__frontier_alt_7564_stored_7610, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_in_dense_7567, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_7564_stored_7610 = glam_release!(__frontier_alt_7564_stored_7610, glam_args)
        else
            _frontier_use_dense_7569 = glam_release!(_frontier_use_dense_7569, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_in_dense_7567, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_1115e5e8b5dd44bba70ac51b7129b734(frontier, __G_T_7554_stored_7560, __frontier_7541_alt_7576, __frontier_7541_in_dense_7579, _G_T_7554, _G_stored_7557, _frontier_7541, _frontier_alt_7564, _frontier_in_dense_7567, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_7541_alt_7576_nnz_count_7580 = glam_release!(___frontier_7541_alt_7576_nnz_count_7580, glam_args)
    __G_T_7554_stored_7560 = glam_release!(__G_T_7554_stored_7560, glam_args)
    __frontier_7541_alt_7576 = glam_release!(__frontier_7541_alt_7576, glam_args)
    __frontier_alt_7564_nnz_count_7568 = glam_release!(__frontier_alt_7564_nnz_count_7568, glam_args)
    _G_T_7554 = glam_release!(_G_T_7554, glam_args)
    _G_stored_7557 = glam_release!(_G_stored_7557, glam_args)
    _frontier_7541 = glam_release!(_frontier_7541, glam_args)
    _frontier_alt_7564 = glam_release!(_frontier_alt_7564, glam_args)
    _unvisited_nnz_count_7558 = glam_release!(_unvisited_nnz_count_7558, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_7567[]
        _frontier_in_dense_7567 = glam_release!(_frontier_in_dense_7567, glam_args)
    else
        _frontier_in_dense_7567 = glam_release!(_frontier_in_dense_7567, glam_args)
    end
    if __frontier_7541_in_dense_7579[]
        __frontier_7541_in_dense_7579 = glam_release!(__frontier_7541_in_dense_7579, glam_args)
    else
        __frontier_7541_in_dense_7579 = glam_release!(__frontier_7541_in_dense_7579, glam_args)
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
