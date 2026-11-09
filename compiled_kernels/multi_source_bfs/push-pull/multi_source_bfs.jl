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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#1284 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1285 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1284, #init_arg#1285, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_11a0847d3a824c40b2a70c5168ff7fc0_scalars(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

function kernel_11a0847d3a824c40b2a70c5168ff7fc0(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_11a0847d3a824c40b2a70c5168ff7fc0_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#1286 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1287 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1286, #init_arg#1287, G, S, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_4ba043b70e044d17b37f7d7f94164c4b_scalars(v0,v1,v2,v3,v4)
        v3[] := finch_size(v0,0)
        v4[] := finch_size(v1,0)
        return v3,v4,v1,v0,v2
    end
end)

function kernel_4ba043b70e044d17b37f7d7f94164c4b(v0, v1, v2, v3, v4)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_results = kernel_4ba043b70e044d17b37f7d7f94164c4b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1288 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1289 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#1298 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1288, #init_arg#1289, G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#1298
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
    Finch.@finch_kernel function kernel_0818ff8a12df49328f92184fb0b371aa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_0818ff8a12df49328f92184fb0b371aa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_0818ff8a12df49328f92184fb0b371aa_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 3
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#1305 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1306 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1294_stored#1300, #G_T#1294, #G_stored#1297, #frontier#1281, #init_arg#1305, #init_arg#1306, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_a4cedf14773445edae367b137ee063ba_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v1,v2,v3,v4,v10,v11,v5,v0,v6,v7,v8,v9
    end
end)

function kernel_a4cedf14773445edae367b137ee063ba(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_a4cedf14773445edae367b137ee063ba_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 4
# arguments: #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#1307 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1317 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1318 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1294_stored#1300, #G_T#1294, #G_stored#1297, #frontier#1281, #frontier_alt#1304, #frontier_in_dense#1307, #init_arg#1317, #init_arg#1318, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_bb2fcbfda3174154a2bdd2dcd95a08ad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11[] := false
        v12[] := finch_size(v0,0)
        v13[] := finch_size(v0,1)
        return v1,v2,v3,v0,v4,v11,v12,v13,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_bb2fcbfda3174154a2bdd2dcd95a08ad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_bb2fcbfda3174154a2bdd2dcd95a08ad_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13)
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
# arguments: ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#1307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #frontier#1281, #frontier_alt#1304, #frontier_in_dense#1307, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_cb9de3bef3cd4dfb9498b4b5b9cac055_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_cb9de3bef3cd4dfb9498b4b5b9cac055(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_cb9de3bef3cd4dfb9498b4b5b9cac055_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#1298 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#1535 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#1298
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_14d6ecfeb7d5488f84f6883aff56f276_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v1[v34,v33]
                    v0[v34,v33] |= (v35 * v2[])
                    v16[] += Finch.and(v3[v34,v33],v35)
                end
            end
        end
        v15[] += -(v16[])
        for v36 = 1:v17
            for v37 = 1:v18
                v3[v37,v36] &= !(v1[v37,v36])
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v0,v2,v3,v15
    end
end)

function kernel_14d6ecfeb7d5488f84f6883aff56f276(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_14d6ecfeb7d5488f84f6883aff56f276_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: #frontier_stored#1295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#1296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#1299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#1301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#1302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#1303 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #push_pull_condition#1303, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d8f6f1be7a624054aba640b02dc16c1b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1))
        v19[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v6,0),v5[]),1)) * max(min(min(v2[],v7[]),(finch_size(v8,1) / max(max(v2[],v7[]),1))),1))
        v20[] := (v18[] <= v19[])
        return v7,v9,v10,v11,v6,v4,v12,v13,v14,v8,v20,v3,v15,v16,v17,v1
    end
end)

function kernel_d8f6f1be7a624054aba640b02dc16c1b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_d8f6f1be7a624054aba640b02dc16c1b_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, glam_s_v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1281_est#1323 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_use_dense#1321 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1321, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f8a0729301a04c92a7092a7f7770c831_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],finch_size(v1,1)),1)),(finch_size(v4,0) * finch_size(v4,1)))
        v16[] := (v15[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v6,v7,v4,v16,v8,v9,v3,v10,v11,v0,v2,v12,v13,v14,v1
    end
end)

function kernel_f8a0729301a04c92a7092a7f7770c831(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_f8a0729301a04c92a7092a7f7770c831_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 9
# arguments: #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#1281_alt#1316_nnz_count#1320 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited, ###frontier#1281_alt#1316_nnz_count#1320
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_6f3771cd965d4e2eb859935defe467a6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            v14[v35,v32] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[v35,v32])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],false)
            end
        end
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v0,v1,v11,v12,v13,v2,v15
    end
end)

function kernel_6f3771cd965d4e2eb859935defe467a6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_6f3771cd965d4e2eb859935defe467a6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 10
# arguments: ###frontier#1281_alt#1316_stored#1324 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#1281_alt#1316_stored#1325 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_use_dense#1321 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1281_to_sparse#1326 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_to_sparse#1326, ##frontier#1281_use_dense#1321, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f8d6f38c5b3f45bb94c5a555401803d0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v3,v4,v5,v2,v18,v17,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_f8d6f38c5b3f45bb94c5a555401803d0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_f8d6f38c5b3f45bb94c5a555401803d0_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_use_dense#1321 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1321, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_0a0ce148aa2e4d23949610cb08a7630c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        v15[v33,v32] <<Finch.initwrite(false)>>= v34
                    end
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_0a0ce148aa2e4d23949610cb08a7630c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_0a0ce148aa2e4d23949610cb08a7630c_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, v15, v16, v17)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 12
# arguments: #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_use_dense#1321 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1321, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_be5bc770d2834f41b5986f03e2a9193c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            let v36 = v2[v35,v32]
                                let v37 = v1[v35,v33]
                                    if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                        v15[v35,v32] |= Finch.and(Finch.and(v34,v37),v36)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v15,v0,v1,v12,v13,v14,v2
    end
end)

function kernel_be5bc770d2834f41b5986f03e2a9193c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_be5bc770d2834f41b5986f03e2a9193c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 13
# arguments: ##frontier#1281_use_dense#1321 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a99bb38a6f0944c1bbe3bda075dca1de_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_a99bb38a6f0944c1bbe3bda075dca1de(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_a99bb38a6f0944c1bbe3bda075dca1de_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 14
# arguments: #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1281_est#1329 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_use_dense#1327 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1327, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_58a339eee8864abfa81ee77f6182f9e0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(min(finch_size(v0,1),v3[]),(finch_size(v0,1) / max(max(finch_size(v0,1),v3[]),1))),1)),(finch_size(v4,0) * finch_size(v4,1)))
        v16[] := (v15[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v3,v6,v4,v16,v2,v7,v8,v9,v10,v0,v11,v12,v13,v14,v1
    end
end)

function kernel_58a339eee8864abfa81ee77f6182f9e0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_58a339eee8864abfa81ee77f6182f9e0_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 15
# arguments: #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#1281_alt#1316_nnz_count#1320 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#2065 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited, ###frontier#1281_alt#1316_nnz_count#1320
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_1409c316b3654485bca307cfa3c7f6c1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v14 .= false
        v15 .= 0
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[v36,v33],v1[v36,v34]),v35)
                        end
                        v14[v34,v33] |= v16[]
                        v15[] += !isequal(v16[],false)
                    end
                end
            end
        end
        return v3,v4,v5,v14,v1,v6,v7,v8,v9,v0,v10,v11,v12,v13,v2,v15
    end
end)

function kernel_1409c316b3654485bca307cfa3c7f6c1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_1409c316b3654485bca307cfa3c7f6c1_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 16
# arguments: ###frontier#1281_alt#1316_stored#1330 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#1281_alt#1316_stored#1331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_use_dense#1327 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1281_to_sparse#1332 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_to_sparse#1332, ##frontier#1281_use_dense#1327, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
# reuses kernel_f8d6f38c5b3f45bb94c5a555401803d0

# block kernel 17
# arguments: ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_use_dense#1327 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1327, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
# reuses kernel_0a0ce148aa2e4d23949610cb08a7630c

# block kernel 18
# arguments: #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_use_dense#1327 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#2119 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1327, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_079f9793be3f4a658b3d3fd0ae4ad10c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[v36,v33],v1[v36,v34]),v35)
                        end
                        if !isequal(v16[],false)
                            v15[v34,v33] |= v16[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v15,v0,v11,v12,v13,v14,v2
    end
end)

function kernel_079f9793be3f4a658b3d3fd0ae4ad10c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_079f9793be3f4a658b3d3fd0ae4ad10c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 19
# arguments: ##frontier#1281_use_dense#1327 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
# reuses kernel_a99bb38a6f0944c1bbe3bda075dca1de

# block kernel 20
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#1298 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#1592 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#1298
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_942628ab6a6849b0b6e9b988bb3923b7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v1[v34,v33]
                    v0[v34,v33] |= (v35 * v2[])
                    v16[] += Finch.and(v3[v34,v33],v35)
                end
            end
        end
        v15[] += -(v16[])
        for v36 = 1:v17
            for v37 = 1:v18
                v3[v37,v36] &= !(v1[v37,v36])
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v2,v3,v15
    end
end)

function kernel_942628ab6a6849b0b6e9b988bb3923b7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_942628ab6a6849b0b6e9b988bb3923b7_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: #frontier_stored#1295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#1296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#1299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#1301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#1302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#1303 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #push_pull_condition#1303, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c1c80f4350114d5bb2ccf5f64e70f73f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1))
        v19[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v6,0),v5[]),1)) * max(min(min(v2[],v7[]),(finch_size(v8,1) / max(max(v2[],v7[]),1))),1))
        v20[] := (v18[] <= v19[])
        return v7,v9,v10,v11,v6,v4,v12,v13,v14,v15,v20,v3,v8,v16,v17,v1
    end
end)

function kernel_c1c80f4350114d5bb2ccf5f64e70f73f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_c1c80f4350114d5bb2ccf5f64e70f73f_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, glam_s_v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 22
# arguments: #frontier_stored#1334 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#1335 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1281_est#1337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_use_dense#1333 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1333, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b3d78f819fff4a24ba4c435039df45df_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],finch_size(v1,1)),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v18[] := (v17[] > (0.04 * (finch_size(v5,0) * finch_size(v5,1))))
        return v6,v7,v8,v5,v18,v9,v10,v11,v4,v12,v13,v3,v14,v15,v16,v1
    end
end)

function kernel_b3d78f819fff4a24ba4c435039df45df(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_b3d78f819fff4a24ba4c435039df45df_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 23
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#1281_alt#1316_nnz_count#1320 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited, ###frontier#1281_alt#1316_nnz_count#1320
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_156e2d2acea94e0287269912d6dd15e9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            v14[v35,v32] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[v35,v32])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],false)
            end
        end
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v1,v0,v12,v13,v2,v15
    end
end)

function kernel_156e2d2acea94e0287269912d6dd15e9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_156e2d2acea94e0287269912d6dd15e9_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 24
# arguments: ###frontier#1281_alt#1316_stored#1338 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#1281_alt#1316_stored#1339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_use_dense#1333 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1281_to_sparse#1340 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_to_sparse#1340, ##frontier#1281_use_dense#1333, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
# reuses kernel_f8d6f38c5b3f45bb94c5a555401803d0

# block kernel 25
# arguments: ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_use_dense#1333 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1333, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
# reuses kernel_0a0ce148aa2e4d23949610cb08a7630c

# block kernel 26
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_use_dense#1333 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1333, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_8178020368234b5fad8a305a9c422565_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            let v36 = v2[v35,v32]
                                let v37 = v1[v35,v33]
                                    if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                        v15[v35,v32] |= Finch.and(Finch.and(v34,v37),v36)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v15,v12,v1,v0,v13,v14,v2
    end
end)

function kernel_8178020368234b5fad8a305a9c422565(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_8178020368234b5fad8a305a9c422565_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 27
# arguments: ##frontier#1281_use_dense#1333 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
# reuses kernel_a99bb38a6f0944c1bbe3bda075dca1de

# block kernel 28
# arguments: #frontier_stored#1342 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#1343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1281_est#1345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_use_dense#1341 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1341, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b0c0cbfa66d442458e519c5757427234_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(min(v3[],v4[]),(finch_size(v5,1) / max(max(v3[],v4[]),1))),1)),(finch_size(v6,0) * finch_size(v6,1)))
        v18[] := (v17[] > (0.04 * (finch_size(v6,0) * finch_size(v6,1))))
        return v7,v8,v4,v6,v18,v2,v9,v10,v11,v12,v13,v14,v5,v15,v16,v1
    end
end)

function kernel_b0c0cbfa66d442458e519c5757427234(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_b0c0cbfa66d442458e519c5757427234_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#1281_alt#1316_nnz_count#1320 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#2751 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited, ###frontier#1281_alt#1316_nnz_count#1320
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_f3621eb302524cdaa78e4f0f951dceac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v14 .= false
        v15 .= 0
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[Finch.follow(v36),v33],v1[v36,v34]),v35)
                        end
                        v14[v34,v33] |= v16[]
                        v15[] += !isequal(v16[],false)
                    end
                end
            end
        end
        return v3,v4,v5,v14,v1,v6,v7,v8,v9,v10,v11,v0,v12,v13,v2,v15
    end
end)

function kernel_f3621eb302524cdaa78e4f0f951dceac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_f3621eb302524cdaa78e4f0f951dceac_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 30
# arguments: ###frontier#1281_alt#1316_stored#1346 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#1281_alt#1316_stored#1347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_use_dense#1341 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1281_to_sparse#1348 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_to_sparse#1348, ##frontier#1281_use_dense#1341, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
# reuses kernel_f8d6f38c5b3f45bb94c5a555401803d0

# block kernel 31
# arguments: ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_use_dense#1341 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1341, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
# reuses kernel_0a0ce148aa2e4d23949610cb08a7630c

# block kernel 32
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_use_dense#1341 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#2805 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_use_dense#1341, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_674d209a0dad4760a9480688f6c9076d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[Finch.follow(v36),v33],v1[v36,v34]),v35)
                        end
                        if !isequal(v16[],false)
                            v15[v34,v33] |= v16[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v15,v11,v12,v0,v13,v14,v2
    end
end)

function kernel_674d209a0dad4760a9480688f6c9076d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_674d209a0dad4760a9480688f6c9076d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 33
# arguments: ##frontier#1281_use_dense#1341 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited
# reuses kernel_a99bb38a6f0944c1bbe3bda075dca1de

# block kernel 34
# arguments: ##frontier#1281_stored#1310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_stored#1311 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#1312 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1309 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #frontier_use_dense#1309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0bd253aab2174a2393a334aea0905d69_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(v0[],1) * max(v1[],1)),(finch_size(v2,0) * finch_size(v2,1)))
        v19[] := (v18[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v2,v19,v13,v14,v15,v16,v17
    end
end)

function kernel_0bd253aab2174a2393a334aea0905d69(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_0bd253aab2174a2393a334aea0905d69_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 35
# arguments: ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#1304_nnz_count#1308 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited, ##frontier_alt#1304_nnz_count#1308
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_daf2dbb7ea0d4f54938a29e4d879c6e1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= false
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    v15[v34,v33] <<Finch.initwrite(false)>>= v35
                    v16[] += !isequal(v35,false)
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v15,v10,v11,v12,v13,v14,v16
    end
end)

function kernel_daf2dbb7ea0d4f54938a29e4d879c6e1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_daf2dbb7ea0d4f54938a29e4d879c6e1_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 36
# arguments: ##frontier_alt#1304_stored#1313 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#1304_stored#1314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#1309 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#1315 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #frontier_to_sparse#1315, #frontier_use_dense#1309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e216926affcd48578ef94c976cdc252c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v2,v19,v18,v13,v14,v15,v16,v17
    end
end)

function kernel_e216926affcd48578ef94c976cdc252c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_e216926affcd48578ef94c976cdc252c_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 37
# arguments: ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#1309 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #frontier_use_dense#1309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_f277863397f4467188e19428f035bfa0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        v16[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v16,v13,v14,v15
    end
end)

function kernel_f277863397f4467188e19428f035bfa0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_f277863397f4467188e19428f035bfa0_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 38
# arguments: ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#1309 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #frontier_use_dense#1309, G, frontier, level, level_idx, unvisited
# reuses kernel_f277863397f4467188e19428f035bfa0

# block kernel 39
# arguments: ##frontier#1281_stored#1310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_stored#1311 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#1312 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1309 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #frontier_use_dense#1309, G, frontier, level, level_idx, unvisited
# reuses kernel_0bd253aab2174a2393a334aea0905d69

# block kernel 40
# arguments: #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#1304_nnz_count#1308 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, G, frontier, level, level_idx, unvisited, ##frontier_alt#1304_nnz_count#1308
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_28ed59284ac14aa2a61d9d259aad1356_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= false
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    v15[v34,v33] <<Finch.initwrite(false)>>= v35
                    v16[] += !isequal(v35,false)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v15,v10,v11,v12,v13,v14,v16
    end
end)

function kernel_28ed59284ac14aa2a61d9d259aad1356(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_28ed59284ac14aa2a61d9d259aad1356_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 41
# arguments: ##frontier_alt#1304_stored#1313 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#1304_stored#1314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#1309 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#1315 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #frontier_to_sparse#1315, #frontier_use_dense#1309, G, frontier, level, level_idx, unvisited
# reuses kernel_e216926affcd48578ef94c976cdc252c

# block kernel 42
# arguments: #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#1309 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #frontier_use_dense#1309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_2ac57c8ec7794a24b80575e3c8510904_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        v16[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v16,v13,v14,v15
    end
end)

function kernel_2ac57c8ec7794a24b80575e3c8510904(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_2ac57c8ec7794a24b80575e3c8510904_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 43
# arguments: #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#1309 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #frontier_use_dense#1309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_855857de0d814fec8ccf9da5130f84cf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        v16[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v16,v13,v14,v15
    end
end)

function kernel_855857de0d814fec8ccf9da5130f84cf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_855857de0d814fec8ccf9da5130f84cf_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 44
# arguments: #frontier_use_dense#1309 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#1307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #frontier_in_dense#1307, #frontier_use_dense#1309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_815188fa0dad4478ad7fb743baf6c263_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v0,v13,v14,v15,v1,v16
    end
end)

function kernel_815188fa0dad4478ad7fb743baf6c263(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_815188fa0dad4478ad7fb743baf6c263_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v15, v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 45
# arguments: ##frontier_alt#1304_stored#1350 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#1307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #frontier_in_dense#1307, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_aa451d2dd5a242629d19c9ae4889473f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v17
    end
end)

function kernel_aa451d2dd5a242629d19c9ae4889473f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_aa451d2dd5a242629d19c9ae4889473f_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 46
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#1294_stored#1300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1294_stored#1344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1281_alt#1316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#1281_in_dense#1319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1294 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1281 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1304 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#1307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1294_stored#1300, ##G_T#1294_stored#1328, ##G_T#1294_stored#1344, ##frontier#1281_alt#1316, ##frontier#1281_in_dense#1319, #G_T#1294, #G_stored#1297, #G_stored#1322, #G_stored#1336, #frontier#1281, #frontier_alt#1304, #frontier_in_dense#1307, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_0423e7cac88a47d19a4b78290718a10c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                v17[] |= v0[v35,v34]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v17,v16
    end
end)

function kernel_0423e7cac88a47d19a4b78290718a10c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_0423e7cac88a47d19a4b78290718a10c_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_bfs(G, S)
    local _init_arg_1284, _init_arg_1285, level, _init_arg_1286, _init_arg_1287, unvisited, _unvisited_nnz_count_1298, frontier, level_idx, nonempty, _init_arg_1288, _init_arg_1289, _frontier_1281, _G_T_1294, _G_stored_1297, __G_T_1294_stored_1300, _init_arg_1305, _init_arg_1306, _frontier_alt_1304, __frontier_alt_1304_nnz_count_1308, _frontier_in_dense_1307, _init_arg_1317, _init_arg_1318, __frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, __frontier_1281_in_dense_1319, _G_stored_1322, __G_T_1294_stored_1328, _G_stored_1336, __G_T_1294_stored_1344, _unvisited_nnz_delta_1535, _frontier_stored_1295, _frontier_stored_1296, _unvisited_stored_1299, _push_pull_cost_1301, _push_pull_cost_1302, _push_pull_condition_1303, __frontier_1281_est_1323, __frontier_1281_use_dense_1321, ___frontier_1281_alt_1316_stored_1324, ___frontier_1281_alt_1316_stored_1325, __frontier_1281_to_sparse_1326, __frontier_1281_est_1329, __frontier_1281_use_dense_1327, _short_circuit_2065, ___frontier_1281_alt_1316_stored_1330, ___frontier_1281_alt_1316_stored_1331, __frontier_1281_to_sparse_1332, _short_circuit_2119, _unvisited_nnz_delta_1592, _frontier_stored_1334, _frontier_stored_1335, __frontier_1281_est_1337, __frontier_1281_use_dense_1333, ___frontier_1281_alt_1316_stored_1338, ___frontier_1281_alt_1316_stored_1339, __frontier_1281_to_sparse_1340, _frontier_stored_1342, _frontier_stored_1343, __frontier_1281_est_1345, __frontier_1281_use_dense_1341, _short_circuit_2751, ___frontier_1281_alt_1316_stored_1346, ___frontier_1281_alt_1316_stored_1347, __frontier_1281_to_sparse_1348, _short_circuit_2805, __frontier_1281_stored_1310, __frontier_1281_stored_1311, _frontier_est_1312, _frontier_use_dense_1309, __frontier_alt_1304_stored_1313, __frontier_alt_1304_stored_1314, _frontier_to_sparse_1315, __frontier_alt_1304_stored_1350
    glam_args = (G, S, )
    _init_arg_1284 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_1285 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1284, _init_arg_1285, G, S, ) = kernel_11a0847d3a824c40b2a70c5168ff7fc0(S, G, _init_arg_1284, _init_arg_1285)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_1284[]) * Int(_init_arg_1285[]))), Int(_init_arg_1285[])), Int(_init_arg_1284[])))
    _init_arg_1284 = glam_release!(_init_arg_1284, glam_args)
    _init_arg_1285 = glam_release!(_init_arg_1285, glam_args)
    _init_arg_1286 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_1287 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1286, _init_arg_1287, G, S, level, ) = kernel_4ba043b70e044d17b37f7d7f94164c4b(S, G, level, _init_arg_1286, _init_arg_1287)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1286[]) * Int(_init_arg_1287[]))), Int(_init_arg_1287[])), Int(_init_arg_1286[])))
    _init_arg_1286 = glam_release!(_init_arg_1286, glam_args)
    _init_arg_1287 = glam_release!(_init_arg_1287, glam_args)
    _unvisited_nnz_count_1298 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_1298 = glam_release!(_unvisited_nnz_count_1298, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_1288 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_1289 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _unvisited_nnz_count_1298 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1288, _init_arg_1289, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_1298, ) = kernel_0818ff8a12df49328f92184fb0b371aa(S, unvisited, G, level, frontier, level_idx, nonempty, _init_arg_1288, _init_arg_1289, _unvisited_nnz_count_1298, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _frontier_1281 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1288[]) * Int(_init_arg_1289[]))), Int(_init_arg_1289[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_1288[]) + 1)), zeros(Bool, Int(_init_arg_1288[]) * Int(_init_arg_1289[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_1288[])))
    _init_arg_1288 = glam_release!(_init_arg_1288, glam_args)
    _init_arg_1289 = glam_release!(_init_arg_1289, glam_args)
    _G_T_1294 = glam_transpose(G, (1, 0,))
    _G_stored_1297 = glam_dimension_size(G, 1)
    __G_T_1294_stored_1300 = glam_dimension_size(_G_T_1294, 1)
    _init_arg_1305 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_1306 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_1294_stored_1300, _G_T_1294, _G_stored_1297, _frontier_1281, _init_arg_1305, _init_arg_1306, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_a4cedf14773445edae367b137ee063ba(frontier, __G_T_1294_stored_1300, _G_T_1294, _G_stored_1297, _frontier_1281, G, level, level_idx, nonempty, unvisited, _init_arg_1305, _init_arg_1306)
    _frontier_alt_1304 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1305[]) * Int(_init_arg_1306[]))), Int(_init_arg_1306[])), Int(_init_arg_1305[])))
    _init_arg_1305 = glam_release!(_init_arg_1305, glam_args)
    _init_arg_1306 = glam_release!(_init_arg_1306, glam_args)
    __frontier_alt_1304_nnz_count_1308 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_1307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_1317 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_1318 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_1294_stored_1300, _G_T_1294, _G_stored_1297, _frontier_1281, _frontier_alt_1304, _frontier_in_dense_1307, _init_arg_1317, _init_arg_1318, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_bb2fcbfda3174154a2bdd2dcd95a08ad(_frontier_1281, __G_T_1294_stored_1300, _G_T_1294, _G_stored_1297, _frontier_alt_1304, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_1307, _init_arg_1317, _init_arg_1318)
    __frontier_1281_alt_1316 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1317[]) * Int(_init_arg_1318[]))), Int(_init_arg_1318[])), Int(_init_arg_1317[])))
    _init_arg_1317 = glam_release!(_init_arg_1317, glam_args)
    _init_arg_1318 = glam_release!(_init_arg_1318, glam_args)
    ___frontier_1281_alt_1316_nnz_count_1320 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_1281_in_dense_1319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_1294_stored_1300, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _frontier_1281, _frontier_alt_1304, _frontier_in_dense_1307, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_cb9de3bef3cd4dfb9498b4b5b9cac055(__G_T_1294_stored_1300, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _frontier_1281, _frontier_alt_1304, _frontier_in_dense_1307, G, frontier, level, level_idx, nonempty, unvisited, __frontier_1281_in_dense_1319)
    _G_stored_1322 = glam_dimension_size(G, 1)
    __G_T_1294_stored_1328 = glam_dimension_size(_G_T_1294, 1)
    _G_stored_1336 = glam_dimension_size(G, 1)
    __G_T_1294_stored_1344 = glam_dimension_size(_G_T_1294, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_1281_in_dense_1319 = glam_release!(__frontier_1281_in_dense_1319, glam_args)
        if _frontier_in_dense_1307[]
            _frontier_in_dense_1307 = glam_release!(_frontier_in_dense_1307, glam_args)
            _unvisited_nnz_delta_1535 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_1298, ) = kernel_14d6ecfeb7d5488f84f6883aff56f276(level, _frontier_alt_1304, level_idx, unvisited, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, G, frontier, _unvisited_nnz_count_1298, _unvisited_nnz_delta_1535, finch_size(level, 0), finch_size(level, 1))
            _unvisited_nnz_delta_1535 = glam_release!(_unvisited_nnz_delta_1535, glam_args)
            _frontier_stored_1295 = glam_nnz(_frontier_alt_1304, __frontier_alt_1304_nnz_count_1308, 0)
            _frontier_stored_1296 = glam_nnz(_frontier_alt_1304, __frontier_alt_1304_nnz_count_1308, 1)
            _unvisited_stored_1299 = glam_nnz(unvisited, _unvisited_nnz_count_1298, 1)
            _push_pull_cost_1301 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_1302 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_1303 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _push_pull_condition_1303, G, frontier, level, level_idx, unvisited, ) = kernel_d8f6f1be7a624054aba640b02dc16c1b(_frontier_stored_1295, unvisited, _frontier_stored_1296, G, _G_stored_1297, _unvisited_stored_1299, _G_T_1294, __G_T_1294_stored_1300, _frontier_alt_1304, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_stored_1322, _G_stored_1336, _frontier_1281, frontier, level, level_idx, _push_pull_cost_1301, _push_pull_cost_1302, _push_pull_condition_1303)
            _frontier_stored_1295 = glam_release!(_frontier_stored_1295, glam_args)
            _frontier_stored_1296 = glam_release!(_frontier_stored_1296, glam_args)
            _push_pull_cost_1301 = glam_release!(_push_pull_cost_1301, glam_args)
            _push_pull_cost_1302 = glam_release!(_push_pull_cost_1302, glam_args)
            _unvisited_stored_1299 = glam_release!(_unvisited_stored_1299, glam_args)
            if _push_pull_condition_1303[]
                _push_pull_condition_1303 = glam_release!(_push_pull_condition_1303, glam_args)
                __frontier_1281_est_1323 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_1281_use_dense_1321 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1321, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_f8a0729301a04c92a7092a7f7770c831(_frontier_alt_1304, unvisited, G, _G_stored_1322, __frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, _G_T_1294, _G_stored_1297, _G_stored_1336, _frontier_1281, frontier, level, level_idx, __frontier_1281_est_1323, __frontier_1281_use_dense_1321)
                __frontier_1281_est_1323 = glam_release!(__frontier_1281_est_1323, glam_args)
                if __frontier_1281_use_dense_1321[]
                    ___frontier_1281_alt_1316_nnz_count_1320 = glam_release!(___frontier_1281_alt_1316_nnz_count_1320, glam_args)
                    __frontier_1281_alt_1316 = glam_release!(__frontier_1281_alt_1316, glam_args)
                    __frontier_1281_alt_1316 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_1304, 0), finch_size(G, 1), ))
                    ___frontier_1281_alt_1316_nnz_count_1320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ___frontier_1281_alt_1316_nnz_count_1320, ) = kernel_6f3771cd965d4e2eb859935defe467a6(_frontier_alt_1304, G, unvisited, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, frontier, level, level_idx, __frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, finch_size(_frontier_alt_1304, 0), finch_size(_frontier_alt_1304, 1), finch_size(G, 1))
                    __frontier_1281_use_dense_1321 = glam_release!(__frontier_1281_use_dense_1321, glam_args)
                    ___frontier_1281_alt_1316_stored_1324 = glam_nnz(__frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, 0)
                    ___frontier_1281_alt_1316_stored_1325 = glam_nnz(__frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, 1)
                    __frontier_1281_use_dense_1321 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1281_to_sparse_1326 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_to_sparse_1326, __frontier_1281_use_dense_1321, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_f8d6f38c5b3f45bb94c5a555401803d0(___frontier_1281_alt_1316_stored_1324, ___frontier_1281_alt_1316_stored_1325, __frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, __frontier_1281_use_dense_1321, __frontier_1281_to_sparse_1326)
                    ___frontier_1281_alt_1316_stored_1324 = glam_release!(___frontier_1281_alt_1316_stored_1324, glam_args)
                    ___frontier_1281_alt_1316_stored_1325 = glam_release!(___frontier_1281_alt_1316_stored_1325, glam_args)
                    if __frontier_1281_to_sparse_1326[]
                        __frontier_1281_to_sparse_1326 = glam_release!(__frontier_1281_to_sparse_1326, glam_args)
                        _frontier_1281 = glam_release!(_frontier_1281, glam_args)
                        _frontier_1281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1), ))
                        (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1321, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_0a0ce148aa2e4d23949610cb08a7630c(__frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_use_dense_1321, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, _frontier_1281, finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1))
                    else
                        __frontier_1281_to_sparse_1326 = glam_release!(__frontier_1281_to_sparse_1326, glam_args)
                    end
                else
                    _frontier_1281 = glam_release!(_frontier_1281, glam_args)
                    _frontier_1281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_1304, 0), finch_size(G, 1), ))
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1321, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_be5bc770d2834f41b5986f03e2a9193c(_frontier_alt_1304, G, unvisited, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1321, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, frontier, level, level_idx, _frontier_1281, finch_size(_frontier_alt_1304, 0), finch_size(_frontier_alt_1304, 1), finch_size(G, 1))
                end
                __frontier_1281_in_dense_1319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_a99bb38a6f0944c1bbe3bda075dca1de(__frontier_1281_use_dense_1321, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, __frontier_1281_in_dense_1319)
                __frontier_1281_use_dense_1321 = glam_release!(__frontier_1281_use_dense_1321, glam_args)
            else
                _push_pull_condition_1303 = glam_release!(_push_pull_condition_1303, glam_args)
                __frontier_1281_est_1329 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_1281_use_dense_1327 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1327, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_58a339eee8864abfa81ee77f6182f9e0(_frontier_alt_1304, unvisited, _G_T_1294, __G_T_1294_stored_1328, __frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1344, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, G, frontier, level, level_idx, __frontier_1281_est_1329, __frontier_1281_use_dense_1327)
                __frontier_1281_est_1329 = glam_release!(__frontier_1281_est_1329, glam_args)
                if __frontier_1281_use_dense_1327[]
                    ___frontier_1281_alt_1316_nnz_count_1320 = glam_release!(___frontier_1281_alt_1316_nnz_count_1320, glam_args)
                    __frontier_1281_alt_1316 = glam_release!(__frontier_1281_alt_1316, glam_args)
                    __frontier_1281_alt_1316 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_1304, 0), finch_size(_G_T_1294, 0), ))
                    ___frontier_1281_alt_1316_nnz_count_1320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _short_circuit_2065 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ___frontier_1281_alt_1316_nnz_count_1320, ) = kernel_1409c316b3654485bca307cfa3c7f6c1(_frontier_alt_1304, _G_T_1294, unvisited, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, G, frontier, level, level_idx, __frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, _short_circuit_2065, finch_size(_frontier_alt_1304, 0), finch_size(_frontier_alt_1304, 1), finch_size(_G_T_1294, 0))
                    __frontier_1281_use_dense_1327 = glam_release!(__frontier_1281_use_dense_1327, glam_args)
                    _short_circuit_2065 = glam_release!(_short_circuit_2065, glam_args)
                    ___frontier_1281_alt_1316_stored_1330 = glam_nnz(__frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, 0)
                    ___frontier_1281_alt_1316_stored_1331 = glam_nnz(__frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, 1)
                    __frontier_1281_use_dense_1327 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1281_to_sparse_1332 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_to_sparse_1332, __frontier_1281_use_dense_1327, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_f8d6f38c5b3f45bb94c5a555401803d0(___frontier_1281_alt_1316_stored_1330, ___frontier_1281_alt_1316_stored_1331, __frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, __frontier_1281_use_dense_1327, __frontier_1281_to_sparse_1332)
                    ___frontier_1281_alt_1316_stored_1330 = glam_release!(___frontier_1281_alt_1316_stored_1330, glam_args)
                    ___frontier_1281_alt_1316_stored_1331 = glam_release!(___frontier_1281_alt_1316_stored_1331, glam_args)
                    if __frontier_1281_to_sparse_1332[]
                        __frontier_1281_to_sparse_1332 = glam_release!(__frontier_1281_to_sparse_1332, glam_args)
                        _frontier_1281 = glam_release!(_frontier_1281, glam_args)
                        _frontier_1281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1), ))
                        (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1327, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_0a0ce148aa2e4d23949610cb08a7630c(__frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_use_dense_1327, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, _frontier_1281, finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1))
                    else
                        __frontier_1281_to_sparse_1332 = glam_release!(__frontier_1281_to_sparse_1332, glam_args)
                    end
                else
                    _frontier_1281 = glam_release!(_frontier_1281, glam_args)
                    _frontier_1281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_1304, 0), finch_size(_G_T_1294, 0), ))
                    _short_circuit_2119 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1327, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_079f9793be3f4a658b3d3fd0ae4ad10c(_frontier_alt_1304, _G_T_1294, unvisited, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1327, _G_stored_1297, _G_stored_1322, _G_stored_1336, G, frontier, level, level_idx, _frontier_1281, _short_circuit_2119, finch_size(_frontier_alt_1304, 0), finch_size(_frontier_alt_1304, 1), finch_size(_G_T_1294, 0))
                    _short_circuit_2119 = glam_release!(_short_circuit_2119, glam_args)
                end
                __frontier_1281_in_dense_1319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_a99bb38a6f0944c1bbe3bda075dca1de(__frontier_1281_use_dense_1327, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, __frontier_1281_in_dense_1319)
                __frontier_1281_use_dense_1327 = glam_release!(__frontier_1281_use_dense_1327, glam_args)
            end
        else
            _frontier_in_dense_1307 = glam_release!(_frontier_in_dense_1307, glam_args)
            _unvisited_nnz_delta_1592 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_1298, ) = kernel_942628ab6a6849b0b6e9b988bb3923b7(level, frontier, level_idx, unvisited, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, _unvisited_nnz_count_1298, _unvisited_nnz_delta_1592, finch_size(level, 0), finch_size(level, 1))
            _unvisited_nnz_delta_1592 = glam_release!(_unvisited_nnz_delta_1592, glam_args)
            _frontier_stored_1295 = glam_dimension_size(frontier, 0)
            _frontier_stored_1296 = glam_dimension_size(frontier, 1)
            _unvisited_stored_1299 = glam_nnz(unvisited, _unvisited_nnz_count_1298, 1)
            _push_pull_cost_1301 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_1302 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_1303 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _push_pull_condition_1303, G, frontier, level, level_idx, unvisited, ) = kernel_c1c80f4350114d5bb2ccf5f64e70f73f(_frontier_stored_1295, unvisited, _frontier_stored_1296, G, _G_stored_1297, _unvisited_stored_1299, _G_T_1294, __G_T_1294_stored_1300, frontier, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, level, level_idx, _push_pull_cost_1301, _push_pull_cost_1302, _push_pull_condition_1303)
            _frontier_stored_1295 = glam_release!(_frontier_stored_1295, glam_args)
            _frontier_stored_1296 = glam_release!(_frontier_stored_1296, glam_args)
            _push_pull_cost_1301 = glam_release!(_push_pull_cost_1301, glam_args)
            _push_pull_cost_1302 = glam_release!(_push_pull_cost_1302, glam_args)
            _unvisited_stored_1299 = glam_release!(_unvisited_stored_1299, glam_args)
            if _push_pull_condition_1303[]
                _push_pull_condition_1303 = glam_release!(_push_pull_condition_1303, glam_args)
                _frontier_stored_1334 = glam_dimension_size(frontier, 0)
                _frontier_stored_1335 = glam_dimension_size(frontier, 1)
                __frontier_1281_est_1337 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_1281_use_dense_1333 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1333, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_b3d78f819fff4a24ba4c435039df45df(_frontier_stored_1334, unvisited, _frontier_stored_1335, G, _G_stored_1336, __frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, _G_T_1294, _G_stored_1297, _G_stored_1322, _frontier_1281, _frontier_alt_1304, frontier, level, level_idx, __frontier_1281_est_1337, __frontier_1281_use_dense_1333)
                __frontier_1281_est_1337 = glam_release!(__frontier_1281_est_1337, glam_args)
                _frontier_stored_1334 = glam_release!(_frontier_stored_1334, glam_args)
                _frontier_stored_1335 = glam_release!(_frontier_stored_1335, glam_args)
                if __frontier_1281_use_dense_1333[]
                    ___frontier_1281_alt_1316_nnz_count_1320 = glam_release!(___frontier_1281_alt_1316_nnz_count_1320, glam_args)
                    __frontier_1281_alt_1316 = glam_release!(__frontier_1281_alt_1316, glam_args)
                    __frontier_1281_alt_1316 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_1281_alt_1316_nnz_count_1320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ___frontier_1281_alt_1316_nnz_count_1320, ) = kernel_156e2d2acea94e0287269912d6dd15e9(frontier, G, unvisited, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, level, level_idx, __frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_1281_use_dense_1333 = glam_release!(__frontier_1281_use_dense_1333, glam_args)
                    ___frontier_1281_alt_1316_stored_1338 = glam_nnz(__frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, 0)
                    ___frontier_1281_alt_1316_stored_1339 = glam_nnz(__frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, 1)
                    __frontier_1281_use_dense_1333 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1281_to_sparse_1340 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_to_sparse_1340, __frontier_1281_use_dense_1333, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_f8d6f38c5b3f45bb94c5a555401803d0(___frontier_1281_alt_1316_stored_1338, ___frontier_1281_alt_1316_stored_1339, __frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, __frontier_1281_use_dense_1333, __frontier_1281_to_sparse_1340)
                    ___frontier_1281_alt_1316_stored_1338 = glam_release!(___frontier_1281_alt_1316_stored_1338, glam_args)
                    ___frontier_1281_alt_1316_stored_1339 = glam_release!(___frontier_1281_alt_1316_stored_1339, glam_args)
                    if __frontier_1281_to_sparse_1340[]
                        __frontier_1281_to_sparse_1340 = glam_release!(__frontier_1281_to_sparse_1340, glam_args)
                        _frontier_1281 = glam_release!(_frontier_1281, glam_args)
                        _frontier_1281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1), ))
                        (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1333, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_0a0ce148aa2e4d23949610cb08a7630c(__frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_use_dense_1333, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, _frontier_1281, finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1))
                    else
                        __frontier_1281_to_sparse_1340 = glam_release!(__frontier_1281_to_sparse_1340, glam_args)
                    end
                else
                    _frontier_1281 = glam_release!(_frontier_1281, glam_args)
                    _frontier_1281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1333, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_8178020368234b5fad8a305a9c422565(frontier, G, unvisited, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1333, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_alt_1304, level, level_idx, _frontier_1281, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_1281_in_dense_1319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_a99bb38a6f0944c1bbe3bda075dca1de(__frontier_1281_use_dense_1333, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, __frontier_1281_in_dense_1319)
                __frontier_1281_use_dense_1333 = glam_release!(__frontier_1281_use_dense_1333, glam_args)
            else
                _push_pull_condition_1303 = glam_release!(_push_pull_condition_1303, glam_args)
                _frontier_stored_1342 = glam_dimension_size(frontier, 0)
                _frontier_stored_1343 = glam_dimension_size(frontier, 1)
                __frontier_1281_est_1345 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_1281_use_dense_1341 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1341, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_b0c0cbfa66d442458e519c5757427234(_frontier_stored_1342, unvisited, _G_T_1294, _frontier_stored_1343, __G_T_1294_stored_1344, frontier, __frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, level, level_idx, __frontier_1281_est_1345, __frontier_1281_use_dense_1341)
                __frontier_1281_est_1345 = glam_release!(__frontier_1281_est_1345, glam_args)
                _frontier_stored_1342 = glam_release!(_frontier_stored_1342, glam_args)
                _frontier_stored_1343 = glam_release!(_frontier_stored_1343, glam_args)
                if __frontier_1281_use_dense_1341[]
                    ___frontier_1281_alt_1316_nnz_count_1320 = glam_release!(___frontier_1281_alt_1316_nnz_count_1320, glam_args)
                    __frontier_1281_alt_1316 = glam_release!(__frontier_1281_alt_1316, glam_args)
                    __frontier_1281_alt_1316 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(_G_T_1294, 0), ))
                    ___frontier_1281_alt_1316_nnz_count_1320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _short_circuit_2751 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ___frontier_1281_alt_1316_nnz_count_1320, ) = kernel_f3621eb302524cdaa78e4f0f951dceac(frontier, _G_T_1294, unvisited, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, level, level_idx, __frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, _short_circuit_2751, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_1294, 0))
                    __frontier_1281_use_dense_1341 = glam_release!(__frontier_1281_use_dense_1341, glam_args)
                    _short_circuit_2751 = glam_release!(_short_circuit_2751, glam_args)
                    ___frontier_1281_alt_1316_stored_1346 = glam_nnz(__frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, 0)
                    ___frontier_1281_alt_1316_stored_1347 = glam_nnz(__frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, 1)
                    __frontier_1281_use_dense_1341 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1281_to_sparse_1348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_to_sparse_1348, __frontier_1281_use_dense_1341, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_f8d6f38c5b3f45bb94c5a555401803d0(___frontier_1281_alt_1316_stored_1346, ___frontier_1281_alt_1316_stored_1347, __frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, __frontier_1281_use_dense_1341, __frontier_1281_to_sparse_1348)
                    ___frontier_1281_alt_1316_stored_1346 = glam_release!(___frontier_1281_alt_1316_stored_1346, glam_args)
                    ___frontier_1281_alt_1316_stored_1347 = glam_release!(___frontier_1281_alt_1316_stored_1347, glam_args)
                    if __frontier_1281_to_sparse_1348[]
                        __frontier_1281_to_sparse_1348 = glam_release!(__frontier_1281_to_sparse_1348, glam_args)
                        _frontier_1281 = glam_release!(_frontier_1281, glam_args)
                        _frontier_1281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1), ))
                        (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1341, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_0a0ce148aa2e4d23949610cb08a7630c(__frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_use_dense_1341, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, _frontier_1281, finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1))
                    else
                        __frontier_1281_to_sparse_1348 = glam_release!(__frontier_1281_to_sparse_1348, glam_args)
                    end
                else
                    _frontier_1281 = glam_release!(_frontier_1281, glam_args)
                    _frontier_1281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_1294, 0), ))
                    _short_circuit_2805 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1341, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_674d209a0dad4760a9480688f6c9076d(frontier, _G_T_1294, unvisited, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_use_dense_1341, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_alt_1304, G, level, level_idx, _frontier_1281, _short_circuit_2805, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_1294, 0))
                    _short_circuit_2805 = glam_release!(_short_circuit_2805, glam_args)
                end
                __frontier_1281_in_dense_1319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, ) = kernel_a99bb38a6f0944c1bbe3bda075dca1de(__frontier_1281_use_dense_1341, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, __frontier_1281_in_dense_1319)
                __frontier_1281_use_dense_1341 = glam_release!(__frontier_1281_use_dense_1341, glam_args)
            end
        end
        if __frontier_1281_in_dense_1319[]
            __frontier_1281_stored_1310 = glam_nnz(__frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, 0)
            __frontier_1281_stored_1311 = glam_nnz(__frontier_1281_alt_1316, ___frontier_1281_alt_1316_nnz_count_1320, 1)
            _frontier_est_1312 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_1309 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_use_dense_1309, G, frontier, level, level_idx, unvisited, ) = kernel_0bd253aab2174a2393a334aea0905d69(__frontier_1281_stored_1310, __frontier_1281_stored_1311, _frontier_alt_1304, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, G, frontier, level, level_idx, unvisited, _frontier_est_1312, _frontier_use_dense_1309)
            __frontier_1281_stored_1310 = glam_release!(__frontier_1281_stored_1310, glam_args)
            __frontier_1281_stored_1311 = glam_release!(__frontier_1281_stored_1311, glam_args)
            _frontier_est_1312 = glam_release!(_frontier_est_1312, glam_args)
            if _frontier_use_dense_1309[]
                __frontier_alt_1304_nnz_count_1308 = glam_release!(__frontier_alt_1304_nnz_count_1308, glam_args)
                _frontier_alt_1304 = glam_release!(_frontier_alt_1304, glam_args)
                _frontier_alt_1304 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1), ))
                __frontier_alt_1304_nnz_count_1308 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, __frontier_alt_1304_nnz_count_1308, ) = kernel_daf2dbb7ea0d4f54938a29e4d879c6e1(__frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, G, frontier, level, level_idx, unvisited, _frontier_alt_1304, __frontier_alt_1304_nnz_count_1308, finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1))
                _frontier_use_dense_1309 = glam_release!(_frontier_use_dense_1309, glam_args)
                __frontier_alt_1304_stored_1313 = glam_nnz(_frontier_alt_1304, __frontier_alt_1304_nnz_count_1308, 0)
                __frontier_alt_1304_stored_1314 = glam_nnz(_frontier_alt_1304, __frontier_alt_1304_nnz_count_1308, 1)
                _frontier_use_dense_1309 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_1315 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_to_sparse_1315, _frontier_use_dense_1309, G, frontier, level, level_idx, unvisited, ) = kernel_e216926affcd48578ef94c976cdc252c(__frontier_alt_1304_stored_1313, __frontier_alt_1304_stored_1314, _frontier_alt_1304, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, G, frontier, level, level_idx, unvisited, _frontier_use_dense_1309, _frontier_to_sparse_1315)
                __frontier_alt_1304_stored_1313 = glam_release!(__frontier_alt_1304_stored_1313, glam_args)
                __frontier_alt_1304_stored_1314 = glam_release!(__frontier_alt_1304_stored_1314, glam_args)
                if _frontier_to_sparse_1315[]
                    _frontier_to_sparse_1315 = glam_release!(_frontier_to_sparse_1315, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1), ))
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_use_dense_1309, G, frontier, level, level_idx, unvisited, ) = kernel_f277863397f4467188e19428f035bfa0(__frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_use_dense_1309, G, level, level_idx, unvisited, frontier, finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1))
                else
                    _frontier_to_sparse_1315 = glam_release!(_frontier_to_sparse_1315, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1), ))
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_use_dense_1309, G, frontier, level, level_idx, unvisited, ) = kernel_f277863397f4467188e19428f035bfa0(__frontier_1281_alt_1316, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_use_dense_1309, G, level, level_idx, unvisited, frontier, finch_size(__frontier_1281_alt_1316, 0), finch_size(__frontier_1281_alt_1316, 1))
            end
        else
            __frontier_1281_stored_1310 = glam_dimension_size(_frontier_1281, 0)
            __frontier_1281_stored_1311 = glam_dimension_size(_frontier_1281, 1)
            _frontier_est_1312 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_1309 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_use_dense_1309, G, frontier, level, level_idx, unvisited, ) = kernel_0bd253aab2174a2393a334aea0905d69(__frontier_1281_stored_1310, __frontier_1281_stored_1311, _frontier_alt_1304, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, G, frontier, level, level_idx, unvisited, _frontier_est_1312, _frontier_use_dense_1309)
            __frontier_1281_stored_1310 = glam_release!(__frontier_1281_stored_1310, glam_args)
            __frontier_1281_stored_1311 = glam_release!(__frontier_1281_stored_1311, glam_args)
            _frontier_est_1312 = glam_release!(_frontier_est_1312, glam_args)
            if _frontier_use_dense_1309[]
                __frontier_alt_1304_nnz_count_1308 = glam_release!(__frontier_alt_1304_nnz_count_1308, glam_args)
                _frontier_alt_1304 = glam_release!(_frontier_alt_1304, glam_args)
                _frontier_alt_1304 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_1281, 0), finch_size(_frontier_1281, 1), ))
                __frontier_alt_1304_nnz_count_1308 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, level_idx, unvisited, __frontier_alt_1304_nnz_count_1308, ) = kernel_28ed59284ac14aa2a61d9d259aad1356(_frontier_1281, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, G, frontier, level, level_idx, unvisited, _frontier_alt_1304, __frontier_alt_1304_nnz_count_1308, finch_size(_frontier_1281, 0), finch_size(_frontier_1281, 1))
                _frontier_use_dense_1309 = glam_release!(_frontier_use_dense_1309, glam_args)
                __frontier_alt_1304_stored_1313 = glam_nnz(_frontier_alt_1304, __frontier_alt_1304_nnz_count_1308, 0)
                __frontier_alt_1304_stored_1314 = glam_nnz(_frontier_alt_1304, __frontier_alt_1304_nnz_count_1308, 1)
                _frontier_use_dense_1309 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_1315 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_to_sparse_1315, _frontier_use_dense_1309, G, frontier, level, level_idx, unvisited, ) = kernel_e216926affcd48578ef94c976cdc252c(__frontier_alt_1304_stored_1313, __frontier_alt_1304_stored_1314, _frontier_alt_1304, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, G, frontier, level, level_idx, unvisited, _frontier_use_dense_1309, _frontier_to_sparse_1315)
                __frontier_alt_1304_stored_1313 = glam_release!(__frontier_alt_1304_stored_1313, glam_args)
                __frontier_alt_1304_stored_1314 = glam_release!(__frontier_alt_1304_stored_1314, glam_args)
                if _frontier_to_sparse_1315[]
                    _frontier_to_sparse_1315 = glam_release!(_frontier_to_sparse_1315, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_1304, 0), finch_size(_frontier_alt_1304, 1), ))
                    (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_use_dense_1309, G, frontier, level, level_idx, unvisited, ) = kernel_2ac57c8ec7794a24b80575e3c8510904(_frontier_alt_1304, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_use_dense_1309, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_1304, 0), finch_size(_frontier_alt_1304, 1))
                else
                    _frontier_to_sparse_1315 = glam_release!(_frontier_to_sparse_1315, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_1281, 0), finch_size(_frontier_1281, 1), ))
                (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_use_dense_1309, G, frontier, level, level_idx, unvisited, ) = kernel_855857de0d814fec8ccf9da5130f84cf(_frontier_1281, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_alt_1304, _frontier_use_dense_1309, G, level, level_idx, unvisited, frontier, finch_size(_frontier_1281, 0), finch_size(_frontier_1281, 1))
            end
        end
        _frontier_in_dense_1307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_in_dense_1307, _frontier_use_dense_1309, G, frontier, level, level_idx, unvisited, ) = kernel_815188fa0dad4478ad7fb743baf6c263(_frontier_use_dense_1309, level_idx, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, G, frontier, level, unvisited, _frontier_in_dense_1307)
        if _frontier_use_dense_1309[]
            _frontier_use_dense_1309 = glam_release!(_frontier_use_dense_1309, glam_args)
            __frontier_alt_1304_stored_1350 = glam_nnz(_frontier_alt_1304, __frontier_alt_1304_nnz_count_1308, 1)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_in_dense_1307, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_aa451d2dd5a242629d19c9ae4889473f(__frontier_alt_1304_stored_1350, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_in_dense_1307, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_1304_stored_1350 = glam_release!(__frontier_alt_1304_stored_1350, glam_args)
        else
            _frontier_use_dense_1309 = glam_release!(_frontier_use_dense_1309, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_in_dense_1307, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_0423e7cac88a47d19a4b78290718a10c(frontier, __G_T_1294_stored_1300, __G_T_1294_stored_1328, __G_T_1294_stored_1344, __frontier_1281_alt_1316, __frontier_1281_in_dense_1319, _G_T_1294, _G_stored_1297, _G_stored_1322, _G_stored_1336, _frontier_1281, _frontier_alt_1304, _frontier_in_dense_1307, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_1281_alt_1316_nnz_count_1320 = glam_release!(___frontier_1281_alt_1316_nnz_count_1320, glam_args)
    __G_T_1294_stored_1300 = glam_release!(__G_T_1294_stored_1300, glam_args)
    __G_T_1294_stored_1328 = glam_release!(__G_T_1294_stored_1328, glam_args)
    __G_T_1294_stored_1344 = glam_release!(__G_T_1294_stored_1344, glam_args)
    __frontier_1281_alt_1316 = glam_release!(__frontier_1281_alt_1316, glam_args)
    __frontier_alt_1304_nnz_count_1308 = glam_release!(__frontier_alt_1304_nnz_count_1308, glam_args)
    _G_T_1294 = glam_release!(_G_T_1294, glam_args)
    _G_stored_1297 = glam_release!(_G_stored_1297, glam_args)
    _G_stored_1322 = glam_release!(_G_stored_1322, glam_args)
    _G_stored_1336 = glam_release!(_G_stored_1336, glam_args)
    _frontier_1281 = glam_release!(_frontier_1281, glam_args)
    _frontier_alt_1304 = glam_release!(_frontier_alt_1304, glam_args)
    _unvisited_nnz_count_1298 = glam_release!(_unvisited_nnz_count_1298, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_1307[]
        _frontier_in_dense_1307 = glam_release!(_frontier_in_dense_1307, glam_args)
    else
        _frontier_in_dense_1307 = glam_release!(_frontier_in_dense_1307, glam_args)
    end
    if __frontier_1281_in_dense_1319[]
        __frontier_1281_in_dense_1319 = glam_release!(__frontier_1281_in_dense_1319, glam_args)
    else
        __frontier_1281_in_dense_1319 = glam_release!(__frontier_1281_in_dense_1319, glam_args)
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
