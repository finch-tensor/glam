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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2281 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2281, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_8e5c9c6bc5ce482692ee4ac89a749080_scalars(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

function kernel_8e5c9c6bc5ce482692ee4ac89a749080(v0, v1, v2)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_8e5c9c6bc5ce482692ee4ac89a749080_scalars(v0, glam_s_v1, glam_s_v2)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#2282 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2282, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_f8e2e0059a734fd7a37813afe27c48ac_scalars(v0,v1,v2,v3)
        v0[identity(v1[] + 1)] := true
        v3[] := finch_size(v2,0)
        return v3,v2,v0
    end
end)

function kernel_f8e2e0059a734fd7a37813afe27c48ac(v0, v1, v2, v3)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_f8e2e0059a734fd7a37813afe27c48ac_scalars(v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#2283 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2283, G, frontier, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_63c34b4c98d9408ea2cbcffe12d41593_scalars(v0,v1,v2,v3)
        v3[] := finch_size(v0,0)
        return v3,v0,v1,v2
    end
end)

function kernel_63c34b4c98d9408ea2cbcffe12d41593(v0, v1, v2, v3)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_63c34b4c98d9408ea2cbcffe12d41593_scalars(v0, v1, v2, glam_s_v3)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 3
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#2284 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#2308 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2284, G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#2308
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
    Finch.@finch_kernel function kernel_e29107f7d2f749609ce9a732fd521868_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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

function kernel_e29107f7d2f749609ce9a732fd521868(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_e29107f7d2f749609ce9a732fd521868_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #init_arg#2297 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, #G_T#2288, #G_stored#2290, #frontier#2280, #init_arg#2297, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_bb20aa8ce1444f77bbd687edfb0fc76c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := finch_size(v0,0)
        return v1,v2,v3,v4,v10,v5,v0,v6,v7,v8,v9
    end
end)

function kernel_bb20aa8ce1444f77bbd687edfb0fc76c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_bb20aa8ce1444f77bbd687edfb0fc76c_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 5
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#2298 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#2306 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_in_dense#2298, #init_arg#2306, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_338c64aec59047f08c90bb86733ec135_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := false
        v12[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v11,v12,v6,v7,v8,v9,v10,v0
    end
end)

function kernel_338c64aec59047f08c90bb86733ec135(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_338c64aec59047f08c90bb86733ec135_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 6
# arguments: #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2298 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#2329 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_in_dense#2298, #init_arg#2329, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_bc79a0352d4b450fae2b80d14e82393f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := true
        v14[] := finch_size(v0,0)
        return v1,v2,v3,v0,v4,v5,v14,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_bc79a0352d4b450fae2b80d14e82393f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_bc79a0352d4b450fae2b80d14e82393f_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 7
# arguments: ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2298 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_in_dense#2298, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4943cb2925fa4c76ae24a2633408ba78_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := false
        return v0,v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_4943cb2925fa4c76ae24a2633408ba78(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_4943cb2925fa4c76ae24a2633408ba78_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: #unvisited_stored#2310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#2311 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2309 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d5440d95f6174dea8be739acdb03ae95_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(min(v0[],max(finch_size(v1,0),1)),finch_size(v2,0))
        v14[] := (v13[] > (0.04 * finch_size(v2,0)))
        return v3,v4,v5,v6,v7,v1,v8,v14,v9,v10,v11,v12,v2
    end
end)

function kernel_d5440d95f6174dea8be739acdb03ae95(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_d5440d95f6174dea8be739acdb03ae95_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2308 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#2668 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2308
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_338a924170e24e109adfa78c16a1194d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= 0
        for v25 = 1:v14
            let v26 = v1[v25]
                v0[v25] |= (v26 * v2[])
                v13[] += Finch.and(v3[v25],v26)
            end
        end
        v12[] += -(v13[])
        for v27 = 1:v14
            v3[v27] &= !(v1[v27])
        end
        return v4,v5,v6,v7,v8,v1,v9,v10,v11,v0,v2,v3,v12
    end
end)

function kernel_338a924170e24e109adfa78c16a1194d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_338a924170e24e109adfa78c16a1194d_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: #unvisited_stored#2312 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#2309 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2313 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_to_sparse#2313, #unvisited_use_dense#2309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_110b63452fbc42ca85d2fe93457b8e46_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := (v0[] > (0.04 * finch_size(v1,0)))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v3,v4,v5,v6,v7,v8,v14,v13,v9,v10,v11,v12,v1
    end
end)

function kernel_110b63452fbc42ca85d2fe93457b8e46(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_110b63452fbc42ca85d2fe93457b8e46_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2309 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_012cc9d7e1d442c29315eabc6fe5326a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v24 = 1:v13
            let v25 = v0[v24]
                if !isequal(v25,false)
                    v12[v24] <<Finch.initwrite(false)>>= v25
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11,v0
    end
end)

function kernel_012cc9d7e1d442c29315eabc6fe5326a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_012cc9d7e1d442c29315eabc6fe5326a_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 12
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2309 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_4191583624944f658f8c7c317d744a98_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v24 = 1:v13
            let v25 = v3[v24]
                let v26 = v1[v24]
                    v0[v24] |= (v26 * v2[])
                    if !isequal(Finch.and(v25,!(v26)),false)
                        v12[v24] <<Finch.initwrite(false)>>= Finch.and(v25,!(v26))
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v1,v12,v9,v10,v11,v0,v2,v3
    end
end)

function kernel_4191583624944f658f8c7c317d744a98(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_4191583624944f658f8c7c317d744a98_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 13
# arguments: ##unvisited_alt#2305_stored#2314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#2315 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2309 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2309, G, frontier, level, level_idx, unvisited
# reuses kernel_d5440d95f6174dea8be739acdb03ae95

# block kernel 14
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2308 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2308
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
    Finch.@finch_kernel function kernel_e902eb1b54e5449f96dcc5205ac6ef17_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        v12 .= 0
        for v24 = 1:v13
            let v25 = v3[v24]
                let v26 = v1[v24]
                    v0[v24] |= (v26 * v2[])
                    v11[v24] <<Finch.initwrite(false)>>= Finch.and(v25,!(v26))
                    v12[] += !isequal(Finch.and(v25,!(v26)),false)
                end
            end
        end
        return v4,v5,v6,v7,v8,v1,v3,v9,v10,v0,v2,v11,v12
    end
end)

function kernel_e902eb1b54e5449f96dcc5205ac6ef17(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_e902eb1b54e5449f96dcc5205ac6ef17_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 15
# arguments: #unvisited_stored#2316 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#2309 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2317 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_to_sparse#2317, #unvisited_use_dense#2309, G, frontier, level, level_idx, unvisited
# reuses kernel_110b63452fbc42ca85d2fe93457b8e46

# block kernel 16
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2309 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2309, G, frontier, level, level_idx, unvisited
# reuses kernel_012cc9d7e1d442c29315eabc6fe5326a

# block kernel 17
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2309 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_0754bef8b78c4d68a7271870d623bf1a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v24 = 1:v13
            let v25 = v1[v24]
                v0[v24] |= (v25 * v2[])
                v3[v24] &= !(v25)
            end
        end
        return v4,v5,v6,v7,v8,v1,v3,v9,v10,v11,v0,v2,v12
    end
end)

function kernel_0754bef8b78c4d68a7271870d623bf1a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_0754bef8b78c4d68a7271870d623bf1a_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 18
# arguments: #unvisited_use_dense#2309 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, #unvisited_use_dense#2309, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_97c9f1aeb3e44844ab928070b62fc3c3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v13,v0,v8,v9,v10,v11,v12
    end
end)

function kernel_97c9f1aeb3e44844ab928070b62fc3c3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_97c9f1aeb3e44844ab928070b62fc3c3_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: #frontier_stored#2289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2295 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #push_pull_condition#2295, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7119a2a3d6d64d2ea898113695598919_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v16[] := (max(min(finch_size(v4,0),v3[]),1) * max(min(min(v0[],v5[]),(finch_size(v6,0) / max(max(v0[],v5[]),1))),1))
        v17[] := (v15[] <= v16[])
        return v5,v7,v4,v2,v8,v6,v17,v9,v10,v1,v11,v12,v13,v14
    end
end)

function kernel_7119a2a3d6d64d2ea898113695598919(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_7119a2a3d6d64d2ea898113695598919_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 20
# arguments: #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2334 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_est#2335 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2332 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2332, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_cd308cf91a2c487e865e14b1f21a798b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v16[] := (v15[] > (0.04 * finch_size(v4,0)))
        return v5,v4,v16,v6,v7,v8,v0,v9,v10,v1,v11,v12,v13,v14
    end
end)

function kernel_cd308cf91a2c487e865e14b1f21a798b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_cd308cf91a2c487e865e14b1f21a798b_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2280_alt#2328_nnz_count#2331 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited, ###frontier#2280_alt#2328_nnz_count#2331
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_69ec014ac4414e298a22a249c2230732_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= false
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v12[v27] |= Finch.and(Finch.and(v26,v1[v27,v25]),v2[v27])
                    end
                end
            end
        end
        v13 .= 0
        for v28 = 1:v16
            v13[] += !isequal(v12[v28],false)
        end
        return v3,v12,v4,v5,v6,v0,v7,v8,v1,v9,v10,v11,v2,v13
    end
end)

function kernel_69ec014ac4414e298a22a249c2230732(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_69ec014ac4414e298a22a249c2230732_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 22
# arguments: ###frontier#2280_alt#2328_stored#2336 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2332 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2280_to_sparse#2337 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_to_sparse#2337, ##frontier#2280_use_dense#2332, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a8d2359e99b642afa2279492688f21ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := (v0[] > (0.04 * finch_size(v1,0)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v1,v15,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_a8d2359e99b642afa2279492688f21ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_a8d2359e99b642afa2279492688f21ce_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 23
# arguments: ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2332 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2332, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_99172875c35e4fecb39b54ee1b1173d9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    v13[v25] <<Finch.initwrite(false)>>= v26
                end
            end
        end
        return v1,v0,v2,v3,v4,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_99172875c35e4fecb39b54ee1b1173d9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_99172875c35e4fecb39b54ee1b1173d9_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 24
# arguments: #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2332 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2332, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_093979ad2bae431e93acacccb67671e1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= false
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        let v28 = v2[v27]
                            let v29 = v1[v27,v25]
                                if !isequal(Finch.and(Finch.and(v26,v29),v28),false)
                                    v13[v27] |= Finch.and(Finch.and(v26,v29),v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v13,v0,v8,v9,v1,v10,v11,v12,v2
    end
end)

function kernel_093979ad2bae431e93acacccb67671e1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_093979ad2bae431e93acacccb67671e1_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 25
# arguments: ##frontier#2280_use_dense#2332 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_375c375960f14add9e96d82d12d7a07c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_375c375960f14add9e96d82d12d7a07c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_375c375960f14add9e96d82d12d7a07c_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 26
# arguments: #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_stored#2339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_est#2341 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2338 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2338, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_66caaf7feba441619c6763858a5d5bc7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min(finch_size(v0,0),v1[]),1) * max(min(min(finch_size(v2,0),v3[]),(finch_size(v2,0) / max(max(finch_size(v2,0),v3[]),1))),1)),finch_size(v4,0))
        v16[] := (v15[] > (0.04 * finch_size(v4,0)))
        return v5,v4,v16,v0,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_66caaf7feba441619c6763858a5d5bc7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_66caaf7feba441619c6763858a5d5bc7_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 27
# arguments: #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2280_alt#2328_nnz_count#2331 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#3371 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited, ###frontier#2280_alt#2328_nnz_count#2331
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_4a656e3329a748288d0c6394a17e55c4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= false
        v13 .= 0
        for v26 = 1:v16
            let v27 = v2[v26]
                if !isequal(v27,false)
                    v14 .= false
                    for v28 = 1:v15
                        v14[] |= Finch.and(Finch.and(v0[v28],v1[v28,v26]),v27)
                    end
                    v12[v26] |= v14[]
                    v13[] += !isequal(v14[],false)
                end
            end
        end
        return v3,v12,v1,v4,v5,v0,v6,v7,v8,v9,v10,v11,v2,v13
    end
end)

function kernel_4a656e3329a748288d0c6394a17e55c4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_4a656e3329a748288d0c6394a17e55c4_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 28
# arguments: ###frontier#2280_alt#2328_stored#2342 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2338 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2280_to_sparse#2343 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_to_sparse#2343, ##frontier#2280_use_dense#2338, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_a8d2359e99b642afa2279492688f21ce

# block kernel 29
# arguments: ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2338 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2338, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_99172875c35e4fecb39b54ee1b1173d9

# block kernel 30
# arguments: #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2338 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#3415 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2338, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_369ca5e5cf244611bfaa4e2c5b8ac5f5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= false
        for v26 = 1:v16
            let v27 = v2[v26]
                if !isequal(v27,false)
                    v14 .= false
                    for v28 = 1:v15
                        v14[] |= Finch.and(Finch.and(v0[v28],v1[v28,v26]),v27)
                    end
                    if !isequal(v14[],false)
                        v13[v26] |= v14[]
                    end
                end
            end
        end
        return v3,v4,v5,v1,v6,v13,v0,v7,v8,v9,v10,v11,v12,v2
    end
end)

function kernel_369ca5e5cf244611bfaa4e2c5b8ac5f5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_369ca5e5cf244611bfaa4e2c5b8ac5f5_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 31
# arguments: ##frontier#2280_use_dense#2338 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_375c375960f14add9e96d82d12d7a07c

# block kernel 32
# arguments: #frontier_stored#2289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2295 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #push_pull_condition#2295, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_7119a2a3d6d64d2ea898113695598919

# block kernel 33
# arguments: #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2305_stored#2346 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_est#2347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2344 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2344, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_cd308cf91a2c487e865e14b1f21a798b

# block kernel 34
# arguments: #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2280_alt#2328_nnz_count#2331 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited, ###frontier#2280_alt#2328_nnz_count#2331
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_7993f877ddcd495aa18dc7eaed46bfef_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= false
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v12[v27] |= Finch.and(Finch.and(v26,v1[v27,v25]),v2[Finch.follow(v27)])
                    end
                end
            end
        end
        v13 .= 0
        for v28 = 1:v16
            v13[] += !isequal(v12[v28],false)
        end
        return v3,v12,v4,v5,v6,v0,v2,v7,v1,v8,v9,v10,v11,v13
    end
end)

function kernel_7993f877ddcd495aa18dc7eaed46bfef(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_7993f877ddcd495aa18dc7eaed46bfef_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 35
# arguments: ###frontier#2280_alt#2328_stored#2348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2344 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2280_to_sparse#2349 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_to_sparse#2349, ##frontier#2280_use_dense#2344, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_a8d2359e99b642afa2279492688f21ce

# block kernel 36
# arguments: ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2344 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2344, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_99172875c35e4fecb39b54ee1b1173d9

# block kernel 37
# arguments: #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2344 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2344, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_edcc8b7a5b1a4f2b9847a132e0896760_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= false
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        let v28 = v2[Finch.follow(v27)]
                            let v29 = v1[v27,v25]
                                if !isequal(Finch.and(Finch.and(v26,v29),v28),false)
                                    v13[v27] |= Finch.and(Finch.and(v26,v29),v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v13,v0,v2,v8,v1,v9,v10,v11,v12
    end
end)

function kernel_edcc8b7a5b1a4f2b9847a132e0896760(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_edcc8b7a5b1a4f2b9847a132e0896760_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 38
# arguments: ##frontier#2280_use_dense#2344 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_375c375960f14add9e96d82d12d7a07c

# block kernel 39
# arguments: #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#2305_stored#2351 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2352 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_est#2353 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2350 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2350, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_66caaf7feba441619c6763858a5d5bc7

# block kernel 40
# arguments: #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2280_alt#2328_nnz_count#2331 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#3927 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited, ###frontier#2280_alt#2328_nnz_count#2331
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_6b2ca0ab017d4d1d9f3f87e53c8743b6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= false
        v13 .= 0
        for v26 = 1:v16
            let v27 = v2[v26]
                if !isequal(v27,false)
                    v14 .= false
                    for v28 = 1:v15
                        v14[] |= Finch.and(Finch.and(v0[v28],v1[v28,v26]),v27)
                    end
                    v12[v26] |= v14[]
                    v13[] += !isequal(v14[],false)
                end
            end
        end
        return v3,v12,v1,v4,v5,v0,v2,v6,v7,v8,v9,v10,v11,v13
    end
end)

function kernel_6b2ca0ab017d4d1d9f3f87e53c8743b6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_6b2ca0ab017d4d1d9f3f87e53c8743b6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 41
# arguments: ###frontier#2280_alt#2328_stored#2354 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2280_to_sparse#2355 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_to_sparse#2355, ##frontier#2280_use_dense#2350, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_a8d2359e99b642afa2279492688f21ce

# block kernel 42
# arguments: ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2350 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2350, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_99172875c35e4fecb39b54ee1b1173d9

# block kernel 43
# arguments: #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2350 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#3971 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2350, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_1a7ab1903a6949c492d60c72ecc03d64_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= false
        for v26 = 1:v16
            let v27 = v2[v26]
                if !isequal(v27,false)
                    v14 .= false
                    for v28 = 1:v15
                        v14[] |= Finch.and(Finch.and(v0[v28],v1[v28,v26]),v27)
                    end
                    if !isequal(v14[],false)
                        v13[v26] |= v14[]
                    end
                end
            end
        end
        return v3,v4,v5,v1,v6,v13,v0,v2,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_1a7ab1903a6949c492d60c72ecc03d64(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_1a7ab1903a6949c492d60c72ecc03d64_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 44
# arguments: ##frontier#2280_use_dense#2350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_375c375960f14add9e96d82d12d7a07c

# block kernel 45
# arguments: #unvisited_stored#2319 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#2384 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#2320 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2318 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2318, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ca73815b6e264626ba277b6d6dbdb7e4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(min(v0[],max((finch_size(v1,0) - v2[]),1)),finch_size(v3,0))
        v15[] := (v14[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v6,v7,v8,v9,v10,v15,v11,v1,v12,v13,v3
    end
end)

function kernel_ca73815b6e264626ba277b6d6dbdb7e4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_ca73815b6e264626ba277b6d6dbdb7e4_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 46
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#2308 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#4221 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2308
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_c4d4e179e3274b4cbbf56ebb0a5ad7e2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= 0
        for v25 = 1:v14
            let v26 = v1[v25]
                v0[v25] |= (v26 * v2[])
                v13[] += Finch.and(v3[v25],v26)
            end
        end
        v12[] += -(v13[])
        for v27 = 1:v14
            v3[v27] &= !(v1[v27])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v1,v0,v2,v3,v12
    end
end)

function kernel_c4d4e179e3274b4cbbf56ebb0a5ad7e2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_c4d4e179e3274b4cbbf56ebb0a5ad7e2_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 47
# arguments: #unvisited_stored#2321 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#2318 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2322 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_to_sparse#2322, #unvisited_use_dense#2318, G, frontier, level, level_idx, unvisited
# reuses kernel_110b63452fbc42ca85d2fe93457b8e46

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2318 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2318, G, frontier, level, level_idx, unvisited
# reuses kernel_012cc9d7e1d442c29315eabc6fe5326a

# block kernel 49
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2318 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2318, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_2028c5c1bd4b4985b11a4785ce52b8c9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v24 = 1:v13
            let v25 = v3[v24]
                let v26 = v1[v24]
                    v0[v24] |= (v26 * v2[])
                    if !isequal(Finch.and(v25,!(v26)),false)
                        v12[v24] <<Finch.initwrite(false)>>= Finch.and(v25,!(v26))
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v12,v10,v11,v1,v0,v2,v3
    end
end)

function kernel_2028c5c1bd4b4985b11a4785ce52b8c9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_2028c5c1bd4b4985b11a4785ce52b8c9_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 50
# arguments: ##unvisited_alt#2305_stored#2323 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#2384 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#2324 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2318 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2318, G, frontier, level, level_idx, unvisited
# reuses kernel_ca73815b6e264626ba277b6d6dbdb7e4

# block kernel 51
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2308 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2308
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
    Finch.@finch_kernel function kernel_5a8f6ed46855479ab772b27e5ec5bbe6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        v12 .= 0
        for v24 = 1:v13
            let v25 = v3[v24]
                let v26 = v1[v24]
                    v0[v24] |= (v26 * v2[])
                    v11[v24] <<Finch.initwrite(false)>>= Finch.and(v25,!(v26))
                    v12[] += !isequal(Finch.and(v25,!(v26)),false)
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v3,v10,v1,v0,v2,v11,v12
    end
end)

function kernel_5a8f6ed46855479ab772b27e5ec5bbe6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_5a8f6ed46855479ab772b27e5ec5bbe6_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 52
# arguments: #unvisited_stored#2325 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#2318 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2326 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_to_sparse#2326, #unvisited_use_dense#2318, G, frontier, level, level_idx, unvisited
# reuses kernel_110b63452fbc42ca85d2fe93457b8e46

# block kernel 53
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2318 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2318, G, frontier, level, level_idx, unvisited
# reuses kernel_012cc9d7e1d442c29315eabc6fe5326a

# block kernel 54
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2318 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_use_dense#2318, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_714a878421a443c0a71b36cd50ed43e6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v24 = 1:v13
            let v25 = v1[v24]
                v0[v24] |= (v25 * v2[])
                v3[v24] &= !(v25)
            end
        end
        return v4,v5,v6,v7,v8,v9,v3,v10,v11,v1,v0,v2,v12
    end
end)

function kernel_714a878421a443c0a71b36cd50ed43e6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_714a878421a443c0a71b36cd50ed43e6_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 55
# arguments: #unvisited_use_dense#2318 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, #unvisited_use_dense#2318, G, frontier, level, level_idx, unvisited
# reuses kernel_97c9f1aeb3e44844ab928070b62fc3c3

# block kernel 56
# arguments: #frontier_stored#2289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2295 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #push_pull_condition#2295, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_67693789abdb4f0fa6a98f62b8db1651_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v16[] := (max(min(finch_size(v4,0),v3[]),1) * max(min(min(v0[],v5[]),(finch_size(v6,0) / max(max(v0[],v5[]),1))),1))
        v17[] := (v15[] <= v16[])
        return v5,v7,v4,v2,v8,v9,v17,v10,v11,v1,v6,v12,v13,v14
    end
end)

function kernel_67693789abdb4f0fa6a98f62b8db1651(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_67693789abdb4f0fa6a98f62b8db1651_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 57
# arguments: #frontier_stored#2357 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_est#2360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2356 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2356, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_2ec2601726f5443bbd22431b32b8cfb1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v17[] := (v16[] > (0.04 * finch_size(v4,0)))
        return v5,v4,v17,v6,v7,v8,v9,v10,v11,v1,v12,v13,v14,v15
    end
end)

function kernel_2ec2601726f5443bbd22431b32b8cfb1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_2ec2601726f5443bbd22431b32b8cfb1_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 58
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2280_alt#2328_nnz_count#2331 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited, ###frontier#2280_alt#2328_nnz_count#2331
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_353123b124c74c77998aafe4b9a6b9cd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= false
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v12[v27] |= Finch.and(Finch.and(v26,v1[v27,v25]),v2[v27])
                    end
                end
            end
        end
        v13 .= 0
        for v28 = 1:v16
            v13[] += !isequal(v12[v28],false)
        end
        return v3,v12,v4,v5,v6,v7,v8,v9,v1,v0,v10,v11,v2,v13
    end
end)

function kernel_353123b124c74c77998aafe4b9a6b9cd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_353123b124c74c77998aafe4b9a6b9cd_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, glam_s_v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 59
# arguments: ###frontier#2280_alt#2328_stored#2361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2280_to_sparse#2362 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_to_sparse#2362, ##frontier#2280_use_dense#2356, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_a8d2359e99b642afa2279492688f21ce

# block kernel 60
# arguments: ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2356 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2356, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_99172875c35e4fecb39b54ee1b1173d9

# block kernel 61
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2356 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2356, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_45aa67798a8646778a29fafbbdf70a6a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= false
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        let v28 = v2[v27]
                            let v29 = v1[v27,v25]
                                if !isequal(Finch.and(Finch.and(v26,v29),v28),false)
                                    v13[v27] |= Finch.and(Finch.and(v26,v29),v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v13,v8,v9,v10,v1,v0,v11,v12,v2
    end
end)

function kernel_45aa67798a8646778a29fafbbdf70a6a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_45aa67798a8646778a29fafbbdf70a6a_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 62
# arguments: ##frontier#2280_use_dense#2356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_375c375960f14add9e96d82d12d7a07c

# block kernel 63
# arguments: #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_stored#2364 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2365 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2288_stored#2366 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_est#2367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2363 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2363, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6d6d301d9ace4f15984b849dd847d833_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((max(min(finch_size(v0,0),v1[]),1) * max(min(min(v2[],v3[]),(finch_size(v4,0) / max(max(v2[],v3[]),1))),1)),finch_size(v5,0))
        v17[] := (v16[] > (0.04 * finch_size(v5,0)))
        return v6,v5,v17,v0,v7,v8,v9,v10,v11,v12,v4,v13,v14,v15
    end
end)

function kernel_6d6d301d9ace4f15984b849dd847d833(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_6d6d301d9ace4f15984b849dd847d833_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 64
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2280_alt#2328_nnz_count#2331 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#4930 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited, ###frontier#2280_alt#2328_nnz_count#2331
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_826613d03f77402d8af8e6cf620265f6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= false
        v13 .= 0
        for v26 = 1:v16
            let v27 = v2[v26]
                if !isequal(v27,false)
                    v14 .= false
                    for v28 = 1:v15
                        v14[] |= Finch.and(Finch.and(v0[Finch.follow(v28)],v1[v28,v26]),v27)
                    end
                    v12[v26] |= v14[]
                    v13[] += !isequal(v14[],false)
                end
            end
        end
        return v3,v12,v1,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v13
    end
end)

function kernel_826613d03f77402d8af8e6cf620265f6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_826613d03f77402d8af8e6cf620265f6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 65
# arguments: ###frontier#2280_alt#2328_stored#2368 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2363 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2280_to_sparse#2369 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_to_sparse#2369, ##frontier#2280_use_dense#2363, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_a8d2359e99b642afa2279492688f21ce

# block kernel 66
# arguments: ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2363 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2363, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_99172875c35e4fecb39b54ee1b1173d9

# block kernel 67
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2363 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4974 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2363, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_34d300f745fb467ea0985bdfed4c05a9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= false
        for v26 = 1:v16
            let v27 = v2[v26]
                if !isequal(v27,false)
                    v14 .= false
                    for v28 = 1:v15
                        v14[] |= Finch.and(Finch.and(v0[Finch.follow(v28)],v1[v28,v26]),v27)
                    end
                    if !isequal(v14[],false)
                        v13[v26] |= v14[]
                    end
                end
            end
        end
        return v3,v4,v5,v1,v6,v13,v7,v8,v9,v10,v0,v11,v12,v2
    end
end)

function kernel_34d300f745fb467ea0985bdfed4c05a9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_34d300f745fb467ea0985bdfed4c05a9_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 68
# arguments: ##frontier#2280_use_dense#2363 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_375c375960f14add9e96d82d12d7a07c

# block kernel 69
# arguments: #frontier_stored#2289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2295 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #push_pull_condition#2295, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_67693789abdb4f0fa6a98f62b8db1651

# block kernel 70
# arguments: #frontier_stored#2371 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2305_stored#2373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_est#2374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2370 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2370, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_2ec2601726f5443bbd22431b32b8cfb1

# block kernel 71
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2280_alt#2328_nnz_count#2331 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited, ###frontier#2280_alt#2328_nnz_count#2331
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_cd7e627e500c48cf89ce05ddceb89bac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= false
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v12[v27] |= Finch.and(Finch.and(v26,v1[v27,v25]),v2[Finch.follow(v27)])
                    end
                end
            end
        end
        v13 .= 0
        for v28 = 1:v16
            v13[] += !isequal(v12[v28],false)
        end
        return v3,v12,v4,v5,v6,v7,v2,v8,v1,v0,v9,v10,v11,v13
    end
end)

function kernel_cd7e627e500c48cf89ce05ddceb89bac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_cd7e627e500c48cf89ce05ddceb89bac_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 72
# arguments: ###frontier#2280_alt#2328_stored#2375 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2370 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2280_to_sparse#2376 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_to_sparse#2376, ##frontier#2280_use_dense#2370, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_a8d2359e99b642afa2279492688f21ce

# block kernel 73
# arguments: ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2370 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2370, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_99172875c35e4fecb39b54ee1b1173d9

# block kernel 74
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2370 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2370, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_643374788d554f09995b7d62d761e277_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= false
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        let v28 = v2[Finch.follow(v27)]
                            let v29 = v1[v27,v25]
                                if !isequal(Finch.and(Finch.and(v26,v29),v28),false)
                                    v13[v27] |= Finch.and(Finch.and(v26,v29),v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v13,v8,v2,v9,v1,v0,v10,v11,v12
    end
end)

function kernel_643374788d554f09995b7d62d761e277(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_643374788d554f09995b7d62d761e277_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 75
# arguments: ##frontier#2280_use_dense#2370 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_375c375960f14add9e96d82d12d7a07c

# block kernel 76
# arguments: #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#2305_stored#2378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2288_stored#2380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_est#2381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2377 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2377, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_6d6d301d9ace4f15984b849dd847d833

# block kernel 77
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2280_alt#2328_nnz_count#2331 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#5490 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited, ###frontier#2280_alt#2328_nnz_count#2331
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_405802c5b0f6478eab52520a64d86d12_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= false
        v13 .= 0
        for v26 = 1:v16
            let v27 = v2[v26]
                if !isequal(v27,false)
                    v14 .= false
                    for v28 = 1:v15
                        v14[] |= Finch.and(Finch.and(v0[Finch.follow(v28)],v1[v28,v26]),v27)
                    end
                    v12[v26] |= v14[]
                    v13[] += !isequal(v14[],false)
                end
            end
        end
        return v3,v12,v1,v4,v5,v6,v2,v7,v8,v0,v9,v10,v11,v13
    end
end)

function kernel_405802c5b0f6478eab52520a64d86d12(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_405802c5b0f6478eab52520a64d86d12_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 78
# arguments: ###frontier#2280_alt#2328_stored#2382 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2377 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2280_to_sparse#2383 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_to_sparse#2383, ##frontier#2280_use_dense#2377, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_a8d2359e99b642afa2279492688f21ce

# block kernel 79
# arguments: ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_use_dense#2377 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2377, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_99172875c35e4fecb39b54ee1b1173d9

# block kernel 80
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_use_dense#2377 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#5534 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_use_dense#2377, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8be5818ec6fb4bba905438a87f4cbaa7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= false
        for v26 = 1:v16
            let v27 = v2[v26]
                if !isequal(v27,false)
                    v14 .= false
                    for v28 = 1:v15
                        v14[] |= Finch.and(Finch.and(v0[Finch.follow(v28)],v1[v28,v26]),v27)
                    end
                    if !isequal(v14[],false)
                        v13[v26] |= v14[]
                    end
                end
            end
        end
        return v3,v4,v5,v1,v6,v13,v7,v2,v8,v9,v0,v10,v11,v12
    end
end)

function kernel_8be5818ec6fb4bba905438a87f4cbaa7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_8be5818ec6fb4bba905438a87f4cbaa7_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 81
# arguments: ##frontier#2280_use_dense#2377 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_375c375960f14add9e96d82d12d7a07c

# block kernel 82
# arguments: ##frontier#2280_stored#2301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2300 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_use_dense#2300, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f7479143d33042d59fc501be41ebcc63_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(max(v0[],1),finch_size(v1,0))
        v16[] := (v15[] > (0.04 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v1,v16,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_f7479143d33042d59fc501be41ebcc63(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_f7479143d33042d59fc501be41ebcc63_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 83
# arguments: ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2296_nnz_count#2299 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited, ##frontier_alt#2296_nnz_count#2299
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_442c574496804ee2b1791f1835a81940_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        v14 .= 0
        for v26 = 1:v15
            let v27 = v0[v26]
                v13[v26] <<Finch.initwrite(false)>>= v27
                v14[] += !isequal(v27,false)
            end
        end
        return v1,v0,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v14
    end
end)

function kernel_442c574496804ee2b1791f1835a81940(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_442c574496804ee2b1791f1835a81940_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 84
# arguments: ##frontier_alt#2296_stored#2303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2300 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2304 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_to_sparse#2304, #frontier_use_dense#2300, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f507619e0ae843f2b5435fc6627aacdc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := (v0[] > (0.04 * finch_size(v1,0)))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v2,v3,v4,v5,v6,v7,v1,v16,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_f507619e0ae843f2b5435fc6627aacdc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_f507619e0ae843f2b5435fc6627aacdc_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 85
# arguments: ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2300 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_use_dense#2300, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_b85c39b5b5db47dd8df9a929acdda918_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            let v27 = v0[v26]
                if !isequal(v27,false)
                    v14[v26] <<Finch.initwrite(false)>>= v27
                end
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

function kernel_b85c39b5b5db47dd8df9a929acdda918(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_b85c39b5b5db47dd8df9a929acdda918_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 86
# arguments: ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2300 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_use_dense#2300, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_b85c39b5b5db47dd8df9a929acdda918

# block kernel 87
# arguments: ##frontier#2280_stored#2301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2300 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_use_dense#2300, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_f7479143d33042d59fc501be41ebcc63

# block kernel 88
# arguments: #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2296_nnz_count#2299 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited, ##frontier_alt#2296_nnz_count#2299
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_bae64bc03f2d4d4bba911c6622be63f6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        v14 .= 0
        for v26 = 1:v15
            let v27 = v0[v26]
                v13[v26] <<Finch.initwrite(false)>>= v27
                v14[] += !isequal(v27,false)
            end
        end
        return v1,v2,v3,v4,v5,v0,v13,v6,v7,v8,v9,v10,v11,v12,v14
    end
end)

function kernel_bae64bc03f2d4d4bba911c6622be63f6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_bae64bc03f2d4d4bba911c6622be63f6_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 89
# arguments: ##frontier_alt#2296_stored#2303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2300 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2304 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_to_sparse#2304, #frontier_use_dense#2300, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
# reuses kernel_f507619e0ae843f2b5435fc6627aacdc

# block kernel 90
# arguments: #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2300 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_use_dense#2300, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_7cf4ec9188744d4f82a37ea8af1dc9de_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            let v27 = v0[v26]
                if !isequal(v27,false)
                    v14[v26] <<Finch.initwrite(false)>>= v27
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

function kernel_7cf4ec9188744d4f82a37ea8af1dc9de(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_7cf4ec9188744d4f82a37ea8af1dc9de_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 91
# arguments: #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2300 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_use_dense#2300, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_9a56dbf2fe19477ebd919138de6558a9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            let v27 = v0[v26]
                if !isequal(v27,false)
                    v14[v26] <<Finch.initwrite(false)>>= v27
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

function kernel_9a56dbf2fe19477ebd919138de6558a9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_9a56dbf2fe19477ebd919138de6558a9_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 92
# arguments: #frontier_use_dense#2300 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2298 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_in_dense#2298, #frontier_use_dense#2300, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_1faf8aa57511459b9b280ba6b334f84e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v15,v0,v9,v10,v11,v12,v13,v1,v14
    end
end)

function kernel_1faf8aa57511459b9b280ba6b334f84e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_1faf8aa57511459b9b280ba6b334f84e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 93
# arguments: ##frontier_alt#2296_stored#2385 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2298 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_in_dense#2298, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_db738803a3fa4061bb5f2261059062b1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v15
    end
end)

function kernel_db738803a3fa4061bb5f2261059062b1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_db738803a3fa4061bb5f2261059062b1_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 94
# arguments: #frontier_stored#2386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2288_stored#2292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2280_alt#2328 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2288 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2280 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2298 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2305 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2288_stored#2292, ##frontier#2280_alt#2328, ##frontier#2280_in_dense#2330, #G_T#2288, #G_stored#2290, #frontier#2280, #frontier_alt#2296, #frontier_in_dense#2298, #unvisited_alt#2305, #unvisited_in_dense#2307, G, frontier, level, level_idx, nonempty, unvisited
# reuses kernel_db738803a3fa4061bb5f2261059062b1

# block kernel 95
# arguments: #unvisited_in_dense#2307 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2280_in_dense#2330 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#2327 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#2280_in_dense#2330, #unvisited_in_alt#2327, level
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4fba844a04cc489e81ece0aac2c7ab40_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_4fba844a04cc489e81ece0aac2c7ab40(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_4fba844a04cc489e81ece0aac2c7ab40_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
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
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function bfs(G, source)
    local _init_arg_2281, frontier, _init_arg_2282, level, _init_arg_2283, unvisited, _unvisited_nnz_count_2308, level_idx, nonempty, _init_arg_2284, _frontier_2280, _G_T_2288, _G_stored_2290, __G_T_2288_stored_2292, _init_arg_2297, _frontier_alt_2296, __frontier_alt_2296_nnz_count_2299, _frontier_in_dense_2298, _init_arg_2306, _unvisited_alt_2305, _unvisited_in_dense_2307, _init_arg_2329, __frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, __frontier_2280_in_dense_2330, _unvisited_stored_2310, _unvisited_est_2311, _unvisited_use_dense_2309, _unvisited_nnz_delta_2668, _unvisited_stored_2312, _unvisited_to_sparse_2313, __unvisited_alt_2305_stored_2314, _unvisited_est_2315, _unvisited_stored_2316, _unvisited_to_sparse_2317, _frontier_stored_2289, _unvisited_stored_2291, _push_pull_cost_2293, _push_pull_cost_2294, _push_pull_condition_2295, _G_stored_2333, _unvisited_stored_2334, __frontier_2280_est_2335, __frontier_2280_use_dense_2332, ___frontier_2280_alt_2328_stored_2336, __frontier_2280_to_sparse_2337, _unvisited_stored_2339, __G_T_2288_stored_2340, __frontier_2280_est_2341, __frontier_2280_use_dense_2338, _short_circuit_3371, ___frontier_2280_alt_2328_stored_2342, __frontier_2280_to_sparse_2343, _short_circuit_3415, _G_stored_2345, __unvisited_alt_2305_stored_2346, __frontier_2280_est_2347, __frontier_2280_use_dense_2344, ___frontier_2280_alt_2328_stored_2348, __frontier_2280_to_sparse_2349, __unvisited_alt_2305_stored_2351, __G_T_2288_stored_2352, __frontier_2280_est_2353, __frontier_2280_use_dense_2350, _short_circuit_3927, ___frontier_2280_alt_2328_stored_2354, __frontier_2280_to_sparse_2355, _short_circuit_3971, _frontier_stored_2384, _unvisited_stored_2319, _unvisited_est_2320, _unvisited_use_dense_2318, _unvisited_nnz_delta_4221, _unvisited_stored_2321, _unvisited_to_sparse_2322, __unvisited_alt_2305_stored_2323, _unvisited_est_2324, _unvisited_stored_2325, _unvisited_to_sparse_2326, _frontier_stored_2357, _G_stored_2358, _unvisited_stored_2359, __frontier_2280_est_2360, __frontier_2280_use_dense_2356, ___frontier_2280_alt_2328_stored_2361, __frontier_2280_to_sparse_2362, _unvisited_stored_2364, _frontier_stored_2365, __G_T_2288_stored_2366, __frontier_2280_est_2367, __frontier_2280_use_dense_2363, _short_circuit_4930, ___frontier_2280_alt_2328_stored_2368, __frontier_2280_to_sparse_2369, _short_circuit_4974, _frontier_stored_2371, _G_stored_2372, __unvisited_alt_2305_stored_2373, __frontier_2280_est_2374, __frontier_2280_use_dense_2370, ___frontier_2280_alt_2328_stored_2375, __frontier_2280_to_sparse_2376, __unvisited_alt_2305_stored_2378, _frontier_stored_2379, __G_T_2288_stored_2380, __frontier_2280_est_2381, __frontier_2280_use_dense_2377, _short_circuit_5490, ___frontier_2280_alt_2328_stored_2382, __frontier_2280_to_sparse_2383, _short_circuit_5534, __frontier_2280_stored_2301, _frontier_est_2302, _frontier_use_dense_2300, __frontier_alt_2296_stored_2303, _frontier_to_sparse_2304, __frontier_alt_2296_stored_2385, _frontier_stored_2386, _unvisited_in_alt_2327
    glam_args = (G, source, )
    _init_arg_2281 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2281, G, source, ) = kernel_8e5c9c6bc5ce482692ee4ac89a749080(G, source, _init_arg_2281)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2281[]))), Int(_init_arg_2281[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2281[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2281 = glam_release!(_init_arg_2281, glam_args)
    _init_arg_2282 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2282, G, frontier, ) = kernel_f8e2e0059a734fd7a37813afe27c48ac(frontier, source, G, _init_arg_2282)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_2282[]))), Int(_init_arg_2282[])))
    _init_arg_2282 = glam_release!(_init_arg_2282, glam_args)
    _init_arg_2283 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2283, G, frontier, level, ) = kernel_63c34b4c98d9408ea2cbcffe12d41593(G, frontier, level, _init_arg_2283)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2283[]))), Int(_init_arg_2283[])))
    _init_arg_2283 = glam_release!(_init_arg_2283, glam_args)
    _unvisited_nnz_count_2308 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_2308 = glam_release!(_unvisited_nnz_count_2308, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2284 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _unvisited_nnz_count_2308 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2284, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_2308, ) = kernel_e29107f7d2f749609ce9a732fd521868(unvisited, frontier, G, level, level_idx, nonempty, _init_arg_2284, _unvisited_nnz_count_2308, finch_size(unvisited, 0))
    _frontier_2280 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2284[]))), Int(_init_arg_2284[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2284[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2284 = glam_release!(_init_arg_2284, glam_args)
    _G_T_2288 = glam_transpose(G, (1, 0,))
    _G_stored_2290 = glam_dimension_size(G, 1)
    __G_T_2288_stored_2292 = glam_dimension_size(_G_T_2288, 1)
    _init_arg_2297 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _init_arg_2297, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_bb20aa8ce1444f77bbd687edfb0fc76c(frontier, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, G, level, level_idx, nonempty, unvisited, _init_arg_2297)
    _frontier_alt_2296 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2297[]))), Int(_init_arg_2297[])))
    _init_arg_2297 = glam_release!(_init_arg_2297, glam_args)
    __frontier_alt_2296_nnz_count_2299 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_2298 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2306 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_in_dense_2298, _init_arg_2306, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_338c64aec59047f08c90bb86733ec135(unvisited, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, G, frontier, level, level_idx, nonempty, _frontier_in_dense_2298, _init_arg_2306)
    _unvisited_alt_2305 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2306[]))), Int(_init_arg_2306[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2306[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2306 = glam_release!(_init_arg_2306, glam_args)
    _unvisited_in_dense_2307 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2329 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_in_dense_2298, _init_arg_2329, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_bc79a0352d4b450fae2b80d14e82393f(_frontier_2280, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _frontier_in_dense_2298, _unvisited_alt_2305, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_in_dense_2307, _init_arg_2329)
    __frontier_2280_alt_2328 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2329[]))), Int(_init_arg_2329[])))
    _init_arg_2329 = glam_release!(_init_arg_2329, glam_args)
    ___frontier_2280_alt_2328_nnz_count_2331 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_2280_in_dense_2330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_in_dense_2298, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_4943cb2925fa4c76ae24a2633408ba78(__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_in_dense_2298, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, nonempty, unvisited, __frontier_2280_in_dense_2330)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_2280_in_dense_2330 = glam_release!(__frontier_2280_in_dense_2330, glam_args)
        if _frontier_in_dense_2298[]
            _frontier_in_dense_2298 = glam_release!(_frontier_in_dense_2298, glam_args)
            if _unvisited_in_dense_2307[]
                _unvisited_in_dense_2307 = glam_release!(_unvisited_in_dense_2307, glam_args)
                _unvisited_stored_2310 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                _unvisited_est_2311 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2309 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2309, G, frontier, level, level_idx, unvisited, ) = kernel_d5440d95f6174dea8be739acdb03ae95(_unvisited_stored_2310, _frontier_alt_2296, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, G, frontier, level, level_idx, _unvisited_est_2311, _unvisited_use_dense_2309)
                _unvisited_est_2311 = glam_release!(_unvisited_est_2311, glam_args)
                _unvisited_stored_2310 = glam_release!(_unvisited_stored_2310, glam_args)
                if _unvisited_use_dense_2309[]
                    _unvisited_nnz_delta_2668 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2308, ) = kernel_338a924170e24e109adfa78c16a1194d(level, _frontier_alt_2296, level_idx, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, G, frontier, _unvisited_nnz_count_2308, _unvisited_nnz_delta_2668, finch_size(level, 0))
                    _unvisited_nnz_delta_2668 = glam_release!(_unvisited_nnz_delta_2668, glam_args)
                    _unvisited_use_dense_2309 = glam_release!(_unvisited_use_dense_2309, glam_args)
                    _unvisited_stored_2312 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                    _unvisited_use_dense_2309 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2313 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_to_sparse_2313, _unvisited_use_dense_2309, G, frontier, level, level_idx, unvisited, ) = kernel_110b63452fbc42ca85d2fe93457b8e46(_unvisited_stored_2312, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, frontier, level, level_idx, _unvisited_use_dense_2309, _unvisited_to_sparse_2313)
                    _unvisited_stored_2312 = glam_release!(_unvisited_stored_2312, glam_args)
                    if _unvisited_to_sparse_2313[]
                        _unvisited_to_sparse_2313 = glam_release!(_unvisited_to_sparse_2313, glam_args)
                        _unvisited_alt_2305 = glam_release!(_unvisited_alt_2305, glam_args)
                        _unvisited_alt_2305 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2309, G, frontier, level, level_idx, unvisited, ) = kernel_012cc9d7e1d442c29315eabc6fe5326a(unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_use_dense_2309, G, frontier, level, level_idx, _unvisited_alt_2305, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2313 = glam_release!(_unvisited_to_sparse_2313, glam_args)
                    end
                else
                    _unvisited_alt_2305 = glam_release!(_unvisited_alt_2305, glam_args)
                    _unvisited_alt_2305 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2309, G, frontier, level, level_idx, unvisited, ) = kernel_4191583624944f658f8c7c317d744a98(level, _frontier_alt_2296, level_idx, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_use_dense_2309, G, frontier, _unvisited_alt_2305, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_2307 = glam_release!(_unvisited_in_dense_2307, glam_args)
                __unvisited_alt_2305_stored_2314 = glam_dimension_size(_unvisited_alt_2305, 0)
                _unvisited_est_2315 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2309 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2309, G, frontier, level, level_idx, unvisited, ) = kernel_d5440d95f6174dea8be739acdb03ae95(__unvisited_alt_2305_stored_2314, _frontier_alt_2296, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, G, frontier, level, level_idx, _unvisited_est_2315, _unvisited_use_dense_2309)
                __unvisited_alt_2305_stored_2314 = glam_release!(__unvisited_alt_2305_stored_2314, glam_args)
                _unvisited_est_2315 = glam_release!(_unvisited_est_2315, glam_args)
                if _unvisited_use_dense_2309[]
                    _unvisited_nnz_count_2308 = glam_release!(_unvisited_nnz_count_2308, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_2308 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2308, ) = kernel_e902eb1b54e5449f96dcc5205ac6ef17(level, _frontier_alt_2296, level_idx, _unvisited_alt_2305, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, G, frontier, unvisited, _unvisited_nnz_count_2308, finch_size(level, 0))
                    _unvisited_use_dense_2309 = glam_release!(_unvisited_use_dense_2309, glam_args)
                    _unvisited_stored_2316 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                    _unvisited_use_dense_2309 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2317 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_to_sparse_2317, _unvisited_use_dense_2309, G, frontier, level, level_idx, unvisited, ) = kernel_110b63452fbc42ca85d2fe93457b8e46(_unvisited_stored_2316, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, frontier, level, level_idx, _unvisited_use_dense_2309, _unvisited_to_sparse_2317)
                    _unvisited_stored_2316 = glam_release!(_unvisited_stored_2316, glam_args)
                    if _unvisited_to_sparse_2317[]
                        _unvisited_to_sparse_2317 = glam_release!(_unvisited_to_sparse_2317, glam_args)
                        _unvisited_alt_2305 = glam_release!(_unvisited_alt_2305, glam_args)
                        _unvisited_alt_2305 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2309, G, frontier, level, level_idx, unvisited, ) = kernel_012cc9d7e1d442c29315eabc6fe5326a(unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_use_dense_2309, G, frontier, level, level_idx, _unvisited_alt_2305, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2317 = glam_release!(_unvisited_to_sparse_2317, glam_args)
                    end
                else
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2309, G, frontier, level, level_idx, unvisited, ) = kernel_0754bef8b78c4d68a7271870d623bf1a(level, _frontier_alt_2296, level_idx, _unvisited_alt_2305, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_use_dense_2309, G, frontier, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_2307 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, _unvisited_use_dense_2309, G, frontier, level, level_idx, unvisited, ) = kernel_97c9f1aeb3e44844ab928070b62fc3c3(_unvisited_use_dense_2309, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2307)
            _frontier_stored_2289 = glam_nnz(_frontier_alt_2296, __frontier_alt_2296_nnz_count_2299, 0)
            if _unvisited_use_dense_2309[]
                _unvisited_use_dense_2309 = glam_release!(_unvisited_use_dense_2309, glam_args)
                _unvisited_stored_2291 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                _push_pull_cost_2293 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2295 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _push_pull_condition_2295, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_7119a2a3d6d64d2ea898113695598919(_frontier_stored_2289, G, _G_stored_2290, _unvisited_stored_2291, _G_T_2288, __G_T_2288_stored_2292, _frontier_alt_2296, __frontier_2280_alt_2328, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, frontier, level, level_idx, unvisited, _push_pull_cost_2293, _push_pull_cost_2294, _push_pull_condition_2295)
                _frontier_stored_2289 = glam_release!(_frontier_stored_2289, glam_args)
                _push_pull_cost_2293 = glam_release!(_push_pull_cost_2293, glam_args)
                _push_pull_cost_2294 = glam_release!(_push_pull_cost_2294, glam_args)
                _unvisited_stored_2291 = glam_release!(_unvisited_stored_2291, glam_args)
                if _push_pull_condition_2295[]
                    _push_pull_condition_2295 = glam_release!(_push_pull_condition_2295, glam_args)
                    _G_stored_2333 = glam_dimension_size(G, 1)
                    _unvisited_stored_2334 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                    __frontier_2280_est_2335 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2280_use_dense_2332 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2332, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_cd308cf91a2c487e865e14b1f21a798b(_frontier_alt_2296, G, _G_stored_2333, _unvisited_stored_2334, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, frontier, level, level_idx, unvisited, __frontier_2280_est_2335, __frontier_2280_use_dense_2332)
                    __frontier_2280_est_2335 = glam_release!(__frontier_2280_est_2335, glam_args)
                    _G_stored_2333 = glam_release!(_G_stored_2333, glam_args)
                    _unvisited_stored_2334 = glam_release!(_unvisited_stored_2334, glam_args)
                    if __frontier_2280_use_dense_2332[]
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_release!(___frontier_2280_alt_2328_nnz_count_2331, glam_args)
                        __frontier_2280_alt_2328 = glam_release!(__frontier_2280_alt_2328, glam_args)
                        __frontier_2280_alt_2328 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ___frontier_2280_alt_2328_nnz_count_2331, ) = kernel_69ec014ac4414e298a22a249c2230732(_frontier_alt_2296, G, unvisited, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, frontier, level, level_idx, __frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, finch_size(_frontier_alt_2296, 0), finch_size(G, 1))
                        __frontier_2280_use_dense_2332 = glam_release!(__frontier_2280_use_dense_2332, glam_args)
                        ___frontier_2280_alt_2328_stored_2336 = glam_nnz(__frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, 0)
                        __frontier_2280_use_dense_2332 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2280_to_sparse_2337 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_to_sparse_2337, __frontier_2280_use_dense_2332, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_a8d2359e99b642afa2279492688f21ce(___frontier_2280_alt_2328_stored_2336, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_use_dense_2332, __frontier_2280_to_sparse_2337)
                        ___frontier_2280_alt_2328_stored_2336 = glam_release!(___frontier_2280_alt_2328_stored_2336, glam_args)
                        if __frontier_2280_to_sparse_2337[]
                            __frontier_2280_to_sparse_2337 = glam_release!(__frontier_2280_to_sparse_2337, glam_args)
                            _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                            _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2280_alt_2328, 0), ))
                            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2332, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_99172875c35e4fecb39b54ee1b1173d9(__frontier_2280_alt_2328, __G_T_2288_stored_2292, __frontier_2280_use_dense_2332, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_2280, finch_size(__frontier_2280_alt_2328, 0))
                        else
                            __frontier_2280_to_sparse_2337 = glam_release!(__frontier_2280_to_sparse_2337, glam_args)
                        end
                    else
                        _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                        _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2332, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_093979ad2bae431e93acacccb67671e1(_frontier_alt_2296, G, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2332, _G_T_2288, _G_stored_2290, _unvisited_alt_2305, _unvisited_in_dense_2307, frontier, level, level_idx, _frontier_2280, finch_size(_frontier_alt_2296, 0), finch_size(G, 1))
                    end
                    __frontier_2280_in_dense_2330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_375c375960f14add9e96d82d12d7a07c(__frontier_2280_use_dense_2332, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_in_dense_2330)
                    __frontier_2280_use_dense_2332 = glam_release!(__frontier_2280_use_dense_2332, glam_args)
                else
                    _push_pull_condition_2295 = glam_release!(_push_pull_condition_2295, glam_args)
                    _unvisited_stored_2339 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                    __G_T_2288_stored_2340 = glam_dimension_size(_G_T_2288, 1)
                    __frontier_2280_est_2341 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2280_use_dense_2338 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2338, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_66caaf7feba441619c6763858a5d5bc7(_G_T_2288, _unvisited_stored_2339, _frontier_alt_2296, __G_T_2288_stored_2340, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_est_2341, __frontier_2280_use_dense_2338)
                    __G_T_2288_stored_2340 = glam_release!(__G_T_2288_stored_2340, glam_args)
                    __frontier_2280_est_2341 = glam_release!(__frontier_2280_est_2341, glam_args)
                    _unvisited_stored_2339 = glam_release!(_unvisited_stored_2339, glam_args)
                    if __frontier_2280_use_dense_2338[]
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_release!(___frontier_2280_alt_2328_nnz_count_2331, glam_args)
                        __frontier_2280_alt_2328 = glam_release!(__frontier_2280_alt_2328, glam_args)
                        __frontier_2280_alt_2328 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2288, 0), ))
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_3371 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ___frontier_2280_alt_2328_nnz_count_2331, ) = kernel_4a656e3329a748288d0c6394a17e55c4(_frontier_alt_2296, _G_T_2288, unvisited, __G_T_2288_stored_2292, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, __frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, _short_circuit_3371, finch_size(_frontier_alt_2296, 0), finch_size(_G_T_2288, 0))
                        __frontier_2280_use_dense_2338 = glam_release!(__frontier_2280_use_dense_2338, glam_args)
                        _short_circuit_3371 = glam_release!(_short_circuit_3371, glam_args)
                        ___frontier_2280_alt_2328_stored_2342 = glam_nnz(__frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, 0)
                        __frontier_2280_use_dense_2338 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2280_to_sparse_2343 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_to_sparse_2343, __frontier_2280_use_dense_2338, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_a8d2359e99b642afa2279492688f21ce(___frontier_2280_alt_2328_stored_2342, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_use_dense_2338, __frontier_2280_to_sparse_2343)
                        ___frontier_2280_alt_2328_stored_2342 = glam_release!(___frontier_2280_alt_2328_stored_2342, glam_args)
                        if __frontier_2280_to_sparse_2343[]
                            __frontier_2280_to_sparse_2343 = glam_release!(__frontier_2280_to_sparse_2343, glam_args)
                            _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                            _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2280_alt_2328, 0), ))
                            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2338, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_99172875c35e4fecb39b54ee1b1173d9(__frontier_2280_alt_2328, __G_T_2288_stored_2292, __frontier_2280_use_dense_2338, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_2280, finch_size(__frontier_2280_alt_2328, 0))
                        else
                            __frontier_2280_to_sparse_2343 = glam_release!(__frontier_2280_to_sparse_2343, glam_args)
                        end
                    else
                        _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                        _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2288, 0), ))
                        _short_circuit_3415 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2338, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_369ca5e5cf244611bfaa4e2c5b8ac5f5(_frontier_alt_2296, _G_T_2288, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2338, _G_stored_2290, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, _frontier_2280, _short_circuit_3415, finch_size(_frontier_alt_2296, 0), finch_size(_G_T_2288, 0))
                        _short_circuit_3415 = glam_release!(_short_circuit_3415, glam_args)
                    end
                    __frontier_2280_in_dense_2330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_375c375960f14add9e96d82d12d7a07c(__frontier_2280_use_dense_2338, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_in_dense_2330)
                    __frontier_2280_use_dense_2338 = glam_release!(__frontier_2280_use_dense_2338, glam_args)
                end
            else
                _unvisited_use_dense_2309 = glam_release!(_unvisited_use_dense_2309, glam_args)
                _unvisited_stored_2291 = glam_dimension_size(_unvisited_alt_2305, 0)
                _push_pull_cost_2293 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2295 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _push_pull_condition_2295, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_7119a2a3d6d64d2ea898113695598919(_frontier_stored_2289, G, _G_stored_2290, _unvisited_stored_2291, _G_T_2288, __G_T_2288_stored_2292, _frontier_alt_2296, __frontier_2280_alt_2328, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, frontier, level, level_idx, unvisited, _push_pull_cost_2293, _push_pull_cost_2294, _push_pull_condition_2295)
                _frontier_stored_2289 = glam_release!(_frontier_stored_2289, glam_args)
                _push_pull_cost_2293 = glam_release!(_push_pull_cost_2293, glam_args)
                _push_pull_cost_2294 = glam_release!(_push_pull_cost_2294, glam_args)
                _unvisited_stored_2291 = glam_release!(_unvisited_stored_2291, glam_args)
                if _push_pull_condition_2295[]
                    _push_pull_condition_2295 = glam_release!(_push_pull_condition_2295, glam_args)
                    _G_stored_2345 = glam_dimension_size(G, 1)
                    __unvisited_alt_2305_stored_2346 = glam_dimension_size(_unvisited_alt_2305, 0)
                    __frontier_2280_est_2347 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2280_use_dense_2344 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2344, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_cd308cf91a2c487e865e14b1f21a798b(_frontier_alt_2296, G, _G_stored_2345, __unvisited_alt_2305_stored_2346, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, frontier, level, level_idx, unvisited, __frontier_2280_est_2347, __frontier_2280_use_dense_2344)
                    __frontier_2280_est_2347 = glam_release!(__frontier_2280_est_2347, glam_args)
                    __unvisited_alt_2305_stored_2346 = glam_release!(__unvisited_alt_2305_stored_2346, glam_args)
                    _G_stored_2345 = glam_release!(_G_stored_2345, glam_args)
                    if __frontier_2280_use_dense_2344[]
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_release!(___frontier_2280_alt_2328_nnz_count_2331, glam_args)
                        __frontier_2280_alt_2328 = glam_release!(__frontier_2280_alt_2328, glam_args)
                        __frontier_2280_alt_2328 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ___frontier_2280_alt_2328_nnz_count_2331, ) = kernel_7993f877ddcd495aa18dc7eaed46bfef(_frontier_alt_2296, G, _unvisited_alt_2305, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_in_dense_2307, frontier, level, level_idx, unvisited, __frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, finch_size(_frontier_alt_2296, 0), finch_size(G, 1))
                        __frontier_2280_use_dense_2344 = glam_release!(__frontier_2280_use_dense_2344, glam_args)
                        ___frontier_2280_alt_2328_stored_2348 = glam_nnz(__frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, 0)
                        __frontier_2280_use_dense_2344 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2280_to_sparse_2349 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_to_sparse_2349, __frontier_2280_use_dense_2344, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_a8d2359e99b642afa2279492688f21ce(___frontier_2280_alt_2328_stored_2348, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_use_dense_2344, __frontier_2280_to_sparse_2349)
                        ___frontier_2280_alt_2328_stored_2348 = glam_release!(___frontier_2280_alt_2328_stored_2348, glam_args)
                        if __frontier_2280_to_sparse_2349[]
                            __frontier_2280_to_sparse_2349 = glam_release!(__frontier_2280_to_sparse_2349, glam_args)
                            _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                            _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2280_alt_2328, 0), ))
                            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2344, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_99172875c35e4fecb39b54ee1b1173d9(__frontier_2280_alt_2328, __G_T_2288_stored_2292, __frontier_2280_use_dense_2344, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_2280, finch_size(__frontier_2280_alt_2328, 0))
                        else
                            __frontier_2280_to_sparse_2349 = glam_release!(__frontier_2280_to_sparse_2349, glam_args)
                        end
                    else
                        _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                        _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2344, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_edcc8b7a5b1a4f2b9847a132e0896760(_frontier_alt_2296, G, _unvisited_alt_2305, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2344, _G_T_2288, _G_stored_2290, _unvisited_in_dense_2307, frontier, level, level_idx, unvisited, _frontier_2280, finch_size(_frontier_alt_2296, 0), finch_size(G, 1))
                    end
                    __frontier_2280_in_dense_2330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_375c375960f14add9e96d82d12d7a07c(__frontier_2280_use_dense_2344, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_in_dense_2330)
                    __frontier_2280_use_dense_2344 = glam_release!(__frontier_2280_use_dense_2344, glam_args)
                else
                    _push_pull_condition_2295 = glam_release!(_push_pull_condition_2295, glam_args)
                    __unvisited_alt_2305_stored_2351 = glam_dimension_size(_unvisited_alt_2305, 0)
                    __G_T_2288_stored_2352 = glam_dimension_size(_G_T_2288, 1)
                    __frontier_2280_est_2353 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2280_use_dense_2350 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2350, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_66caaf7feba441619c6763858a5d5bc7(_G_T_2288, __unvisited_alt_2305_stored_2351, _frontier_alt_2296, __G_T_2288_stored_2352, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_est_2353, __frontier_2280_use_dense_2350)
                    __G_T_2288_stored_2352 = glam_release!(__G_T_2288_stored_2352, glam_args)
                    __frontier_2280_est_2353 = glam_release!(__frontier_2280_est_2353, glam_args)
                    __unvisited_alt_2305_stored_2351 = glam_release!(__unvisited_alt_2305_stored_2351, glam_args)
                    if __frontier_2280_use_dense_2350[]
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_release!(___frontier_2280_alt_2328_nnz_count_2331, glam_args)
                        __frontier_2280_alt_2328 = glam_release!(__frontier_2280_alt_2328, glam_args)
                        __frontier_2280_alt_2328 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2288, 0), ))
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_3927 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ___frontier_2280_alt_2328_nnz_count_2331, ) = kernel_6b2ca0ab017d4d1d9f3f87e53c8743b6(_frontier_alt_2296, _G_T_2288, _unvisited_alt_2305, __G_T_2288_stored_2292, _G_stored_2290, _frontier_2280, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, _short_circuit_3927, finch_size(_frontier_alt_2296, 0), finch_size(_G_T_2288, 0))
                        __frontier_2280_use_dense_2350 = glam_release!(__frontier_2280_use_dense_2350, glam_args)
                        _short_circuit_3927 = glam_release!(_short_circuit_3927, glam_args)
                        ___frontier_2280_alt_2328_stored_2354 = glam_nnz(__frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, 0)
                        __frontier_2280_use_dense_2350 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2280_to_sparse_2355 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_to_sparse_2355, __frontier_2280_use_dense_2350, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_a8d2359e99b642afa2279492688f21ce(___frontier_2280_alt_2328_stored_2354, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_use_dense_2350, __frontier_2280_to_sparse_2355)
                        ___frontier_2280_alt_2328_stored_2354 = glam_release!(___frontier_2280_alt_2328_stored_2354, glam_args)
                        if __frontier_2280_to_sparse_2355[]
                            __frontier_2280_to_sparse_2355 = glam_release!(__frontier_2280_to_sparse_2355, glam_args)
                            _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                            _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2280_alt_2328, 0), ))
                            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2350, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_99172875c35e4fecb39b54ee1b1173d9(__frontier_2280_alt_2328, __G_T_2288_stored_2292, __frontier_2280_use_dense_2350, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_2280, finch_size(__frontier_2280_alt_2328, 0))
                        else
                            __frontier_2280_to_sparse_2355 = glam_release!(__frontier_2280_to_sparse_2355, glam_args)
                        end
                    else
                        _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                        _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2288, 0), ))
                        _short_circuit_3971 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2350, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_1a7ab1903a6949c492d60c72ecc03d64(_frontier_alt_2296, _G_T_2288, _unvisited_alt_2305, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2350, _G_stored_2290, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_2280, _short_circuit_3971, finch_size(_frontier_alt_2296, 0), finch_size(_G_T_2288, 0))
                        _short_circuit_3971 = glam_release!(_short_circuit_3971, glam_args)
                    end
                    __frontier_2280_in_dense_2330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_375c375960f14add9e96d82d12d7a07c(__frontier_2280_use_dense_2350, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_in_dense_2330)
                    __frontier_2280_use_dense_2350 = glam_release!(__frontier_2280_use_dense_2350, glam_args)
                end
            end
        else
            _frontier_in_dense_2298 = glam_release!(_frontier_in_dense_2298, glam_args)
            _frontier_stored_2384 = glam_dimension_size(frontier, 0)
            if _unvisited_in_dense_2307[]
                _unvisited_in_dense_2307 = glam_release!(_unvisited_in_dense_2307, glam_args)
                _unvisited_stored_2319 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                _unvisited_est_2320 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2318 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2318, G, frontier, level, level_idx, unvisited, ) = kernel_ca73815b6e264626ba277b6d6dbdb7e4(_unvisited_stored_2319, frontier, _frontier_stored_2384, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, level, level_idx, _unvisited_est_2320, _unvisited_use_dense_2318)
                _frontier_stored_2384 = glam_release!(_frontier_stored_2384, glam_args)
                _unvisited_est_2320 = glam_release!(_unvisited_est_2320, glam_args)
                _unvisited_stored_2319 = glam_release!(_unvisited_stored_2319, glam_args)
                if _unvisited_use_dense_2318[]
                    _unvisited_nnz_delta_4221 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2308, ) = kernel_c4d4e179e3274b4cbbf56ebb0a5ad7e2(level, frontier, level_idx, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, _unvisited_nnz_count_2308, _unvisited_nnz_delta_4221, finch_size(level, 0))
                    _unvisited_nnz_delta_4221 = glam_release!(_unvisited_nnz_delta_4221, glam_args)
                    _unvisited_use_dense_2318 = glam_release!(_unvisited_use_dense_2318, glam_args)
                    _unvisited_stored_2321 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                    _unvisited_use_dense_2318 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2322 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_to_sparse_2322, _unvisited_use_dense_2318, G, frontier, level, level_idx, unvisited, ) = kernel_110b63452fbc42ca85d2fe93457b8e46(_unvisited_stored_2321, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, frontier, level, level_idx, _unvisited_use_dense_2318, _unvisited_to_sparse_2322)
                    _unvisited_stored_2321 = glam_release!(_unvisited_stored_2321, glam_args)
                    if _unvisited_to_sparse_2322[]
                        _unvisited_to_sparse_2322 = glam_release!(_unvisited_to_sparse_2322, glam_args)
                        _unvisited_alt_2305 = glam_release!(_unvisited_alt_2305, glam_args)
                        _unvisited_alt_2305 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2318, G, frontier, level, level_idx, unvisited, ) = kernel_012cc9d7e1d442c29315eabc6fe5326a(unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_use_dense_2318, G, frontier, level, level_idx, _unvisited_alt_2305, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2322 = glam_release!(_unvisited_to_sparse_2322, glam_args)
                    end
                else
                    _unvisited_alt_2305 = glam_release!(_unvisited_alt_2305, glam_args)
                    _unvisited_alt_2305 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2318, G, frontier, level, level_idx, unvisited, ) = kernel_2028c5c1bd4b4985b11a4785ce52b8c9(level, frontier, level_idx, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_use_dense_2318, G, _unvisited_alt_2305, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_2307 = glam_release!(_unvisited_in_dense_2307, glam_args)
                __unvisited_alt_2305_stored_2323 = glam_dimension_size(_unvisited_alt_2305, 0)
                _unvisited_est_2324 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2318 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2318, G, frontier, level, level_idx, unvisited, ) = kernel_ca73815b6e264626ba277b6d6dbdb7e4(__unvisited_alt_2305_stored_2323, frontier, _frontier_stored_2384, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, level, level_idx, _unvisited_est_2324, _unvisited_use_dense_2318)
                __unvisited_alt_2305_stored_2323 = glam_release!(__unvisited_alt_2305_stored_2323, glam_args)
                _frontier_stored_2384 = glam_release!(_frontier_stored_2384, glam_args)
                _unvisited_est_2324 = glam_release!(_unvisited_est_2324, glam_args)
                if _unvisited_use_dense_2318[]
                    _unvisited_nnz_count_2308 = glam_release!(_unvisited_nnz_count_2308, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_2308 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2308, ) = kernel_5a8f6ed46855479ab772b27e5ec5bbe6(level, frontier, level_idx, _unvisited_alt_2305, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, G, unvisited, _unvisited_nnz_count_2308, finch_size(level, 0))
                    _unvisited_use_dense_2318 = glam_release!(_unvisited_use_dense_2318, glam_args)
                    _unvisited_stored_2325 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                    _unvisited_use_dense_2318 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2326 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_to_sparse_2326, _unvisited_use_dense_2318, G, frontier, level, level_idx, unvisited, ) = kernel_110b63452fbc42ca85d2fe93457b8e46(_unvisited_stored_2325, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, frontier, level, level_idx, _unvisited_use_dense_2318, _unvisited_to_sparse_2326)
                    _unvisited_stored_2325 = glam_release!(_unvisited_stored_2325, glam_args)
                    if _unvisited_to_sparse_2326[]
                        _unvisited_to_sparse_2326 = glam_release!(_unvisited_to_sparse_2326, glam_args)
                        _unvisited_alt_2305 = glam_release!(_unvisited_alt_2305, glam_args)
                        _unvisited_alt_2305 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2318, G, frontier, level, level_idx, unvisited, ) = kernel_012cc9d7e1d442c29315eabc6fe5326a(unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_use_dense_2318, G, frontier, level, level_idx, _unvisited_alt_2305, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2326 = glam_release!(_unvisited_to_sparse_2326, glam_args)
                    end
                else
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_use_dense_2318, G, frontier, level, level_idx, unvisited, ) = kernel_714a878421a443c0a71b36cd50ed43e6(level, frontier, level_idx, _unvisited_alt_2305, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_use_dense_2318, G, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_2307 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, _unvisited_use_dense_2318, G, frontier, level, level_idx, unvisited, ) = kernel_97c9f1aeb3e44844ab928070b62fc3c3(_unvisited_use_dense_2318, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2307)
            _frontier_stored_2289 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_2318[]
                _unvisited_use_dense_2318 = glam_release!(_unvisited_use_dense_2318, glam_args)
                _unvisited_stored_2291 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                _push_pull_cost_2293 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2295 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _push_pull_condition_2295, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_67693789abdb4f0fa6a98f62b8db1651(_frontier_stored_2289, G, _G_stored_2290, _unvisited_stored_2291, _G_T_2288, __G_T_2288_stored_2292, frontier, __frontier_2280_alt_2328, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, level, level_idx, unvisited, _push_pull_cost_2293, _push_pull_cost_2294, _push_pull_condition_2295)
                _frontier_stored_2289 = glam_release!(_frontier_stored_2289, glam_args)
                _push_pull_cost_2293 = glam_release!(_push_pull_cost_2293, glam_args)
                _push_pull_cost_2294 = glam_release!(_push_pull_cost_2294, glam_args)
                _unvisited_stored_2291 = glam_release!(_unvisited_stored_2291, glam_args)
                if _push_pull_condition_2295[]
                    _push_pull_condition_2295 = glam_release!(_push_pull_condition_2295, glam_args)
                    _frontier_stored_2357 = glam_dimension_size(frontier, 0)
                    _G_stored_2358 = glam_dimension_size(G, 1)
                    _unvisited_stored_2359 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                    __frontier_2280_est_2360 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2280_use_dense_2356 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2356, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_2ec2601726f5443bbd22431b32b8cfb1(_frontier_stored_2357, G, _G_stored_2358, _unvisited_stored_2359, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, frontier, level, level_idx, unvisited, __frontier_2280_est_2360, __frontier_2280_use_dense_2356)
                    __frontier_2280_est_2360 = glam_release!(__frontier_2280_est_2360, glam_args)
                    _G_stored_2358 = glam_release!(_G_stored_2358, glam_args)
                    _frontier_stored_2357 = glam_release!(_frontier_stored_2357, glam_args)
                    _unvisited_stored_2359 = glam_release!(_unvisited_stored_2359, glam_args)
                    if __frontier_2280_use_dense_2356[]
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_release!(___frontier_2280_alt_2328_nnz_count_2331, glam_args)
                        __frontier_2280_alt_2328 = glam_release!(__frontier_2280_alt_2328, glam_args)
                        __frontier_2280_alt_2328 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ___frontier_2280_alt_2328_nnz_count_2331, ) = kernel_353123b124c74c77998aafe4b9a6b9cd(frontier, G, unvisited, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, level, level_idx, __frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2280_use_dense_2356 = glam_release!(__frontier_2280_use_dense_2356, glam_args)
                        ___frontier_2280_alt_2328_stored_2361 = glam_nnz(__frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, 0)
                        __frontier_2280_use_dense_2356 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2280_to_sparse_2362 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_to_sparse_2362, __frontier_2280_use_dense_2356, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_a8d2359e99b642afa2279492688f21ce(___frontier_2280_alt_2328_stored_2361, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_use_dense_2356, __frontier_2280_to_sparse_2362)
                        ___frontier_2280_alt_2328_stored_2361 = glam_release!(___frontier_2280_alt_2328_stored_2361, glam_args)
                        if __frontier_2280_to_sparse_2362[]
                            __frontier_2280_to_sparse_2362 = glam_release!(__frontier_2280_to_sparse_2362, glam_args)
                            _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                            _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2280_alt_2328, 0), ))
                            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2356, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_99172875c35e4fecb39b54ee1b1173d9(__frontier_2280_alt_2328, __G_T_2288_stored_2292, __frontier_2280_use_dense_2356, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_2280, finch_size(__frontier_2280_alt_2328, 0))
                        else
                            __frontier_2280_to_sparse_2362 = glam_release!(__frontier_2280_to_sparse_2362, glam_args)
                        end
                    else
                        _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                        _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2356, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_45aa67798a8646778a29fafbbdf70a6a(frontier, G, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2356, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, level, level_idx, _frontier_2280, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2280_in_dense_2330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_375c375960f14add9e96d82d12d7a07c(__frontier_2280_use_dense_2356, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_in_dense_2330)
                    __frontier_2280_use_dense_2356 = glam_release!(__frontier_2280_use_dense_2356, glam_args)
                else
                    _push_pull_condition_2295 = glam_release!(_push_pull_condition_2295, glam_args)
                    _unvisited_stored_2364 = glam_nnz(unvisited, _unvisited_nnz_count_2308, 0)
                    _frontier_stored_2365 = glam_dimension_size(frontier, 0)
                    __G_T_2288_stored_2366 = glam_dimension_size(_G_T_2288, 1)
                    __frontier_2280_est_2367 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2280_use_dense_2363 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2363, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_6d6d301d9ace4f15984b849dd847d833(_G_T_2288, _unvisited_stored_2364, _frontier_stored_2365, __G_T_2288_stored_2366, frontier, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, level, level_idx, unvisited, __frontier_2280_est_2367, __frontier_2280_use_dense_2363)
                    __G_T_2288_stored_2366 = glam_release!(__G_T_2288_stored_2366, glam_args)
                    __frontier_2280_est_2367 = glam_release!(__frontier_2280_est_2367, glam_args)
                    _frontier_stored_2365 = glam_release!(_frontier_stored_2365, glam_args)
                    _unvisited_stored_2364 = glam_release!(_unvisited_stored_2364, glam_args)
                    if __frontier_2280_use_dense_2363[]
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_release!(___frontier_2280_alt_2328_nnz_count_2331, glam_args)
                        __frontier_2280_alt_2328 = glam_release!(__frontier_2280_alt_2328, glam_args)
                        __frontier_2280_alt_2328 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2288, 0), ))
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_4930 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ___frontier_2280_alt_2328_nnz_count_2331, ) = kernel_826613d03f77402d8af8e6cf620265f6(frontier, _G_T_2288, unvisited, __G_T_2288_stored_2292, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, level, level_idx, __frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, _short_circuit_4930, finch_size(frontier, 0), finch_size(_G_T_2288, 0))
                        __frontier_2280_use_dense_2363 = glam_release!(__frontier_2280_use_dense_2363, glam_args)
                        _short_circuit_4930 = glam_release!(_short_circuit_4930, glam_args)
                        ___frontier_2280_alt_2328_stored_2368 = glam_nnz(__frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, 0)
                        __frontier_2280_use_dense_2363 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2280_to_sparse_2369 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_to_sparse_2369, __frontier_2280_use_dense_2363, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_a8d2359e99b642afa2279492688f21ce(___frontier_2280_alt_2328_stored_2368, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_use_dense_2363, __frontier_2280_to_sparse_2369)
                        ___frontier_2280_alt_2328_stored_2368 = glam_release!(___frontier_2280_alt_2328_stored_2368, glam_args)
                        if __frontier_2280_to_sparse_2369[]
                            __frontier_2280_to_sparse_2369 = glam_release!(__frontier_2280_to_sparse_2369, glam_args)
                            _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                            _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2280_alt_2328, 0), ))
                            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2363, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_99172875c35e4fecb39b54ee1b1173d9(__frontier_2280_alt_2328, __G_T_2288_stored_2292, __frontier_2280_use_dense_2363, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_2280, finch_size(__frontier_2280_alt_2328, 0))
                        else
                            __frontier_2280_to_sparse_2369 = glam_release!(__frontier_2280_to_sparse_2369, glam_args)
                        end
                    else
                        _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                        _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2288, 0), ))
                        _short_circuit_4974 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2363, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_34d300f745fb467ea0985bdfed4c05a9(frontier, _G_T_2288, unvisited, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2363, _G_stored_2290, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, level, level_idx, _frontier_2280, _short_circuit_4974, finch_size(frontier, 0), finch_size(_G_T_2288, 0))
                        _short_circuit_4974 = glam_release!(_short_circuit_4974, glam_args)
                    end
                    __frontier_2280_in_dense_2330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_375c375960f14add9e96d82d12d7a07c(__frontier_2280_use_dense_2363, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_in_dense_2330)
                    __frontier_2280_use_dense_2363 = glam_release!(__frontier_2280_use_dense_2363, glam_args)
                end
            else
                _unvisited_use_dense_2318 = glam_release!(_unvisited_use_dense_2318, glam_args)
                _unvisited_stored_2291 = glam_dimension_size(_unvisited_alt_2305, 0)
                _push_pull_cost_2293 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2295 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _push_pull_condition_2295, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_67693789abdb4f0fa6a98f62b8db1651(_frontier_stored_2289, G, _G_stored_2290, _unvisited_stored_2291, _G_T_2288, __G_T_2288_stored_2292, frontier, __frontier_2280_alt_2328, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, level, level_idx, unvisited, _push_pull_cost_2293, _push_pull_cost_2294, _push_pull_condition_2295)
                _frontier_stored_2289 = glam_release!(_frontier_stored_2289, glam_args)
                _push_pull_cost_2293 = glam_release!(_push_pull_cost_2293, glam_args)
                _push_pull_cost_2294 = glam_release!(_push_pull_cost_2294, glam_args)
                _unvisited_stored_2291 = glam_release!(_unvisited_stored_2291, glam_args)
                if _push_pull_condition_2295[]
                    _push_pull_condition_2295 = glam_release!(_push_pull_condition_2295, glam_args)
                    _frontier_stored_2371 = glam_dimension_size(frontier, 0)
                    _G_stored_2372 = glam_dimension_size(G, 1)
                    __unvisited_alt_2305_stored_2373 = glam_dimension_size(_unvisited_alt_2305, 0)
                    __frontier_2280_est_2374 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2280_use_dense_2370 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2370, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_2ec2601726f5443bbd22431b32b8cfb1(_frontier_stored_2371, G, _G_stored_2372, __unvisited_alt_2305_stored_2373, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, frontier, level, level_idx, unvisited, __frontier_2280_est_2374, __frontier_2280_use_dense_2370)
                    __frontier_2280_est_2374 = glam_release!(__frontier_2280_est_2374, glam_args)
                    __unvisited_alt_2305_stored_2373 = glam_release!(__unvisited_alt_2305_stored_2373, glam_args)
                    _G_stored_2372 = glam_release!(_G_stored_2372, glam_args)
                    _frontier_stored_2371 = glam_release!(_frontier_stored_2371, glam_args)
                    if __frontier_2280_use_dense_2370[]
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_release!(___frontier_2280_alt_2328_nnz_count_2331, glam_args)
                        __frontier_2280_alt_2328 = glam_release!(__frontier_2280_alt_2328, glam_args)
                        __frontier_2280_alt_2328 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ___frontier_2280_alt_2328_nnz_count_2331, ) = kernel_cd7e627e500c48cf89ce05ddceb89bac(frontier, G, _unvisited_alt_2305, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_in_dense_2307, level, level_idx, unvisited, __frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2280_use_dense_2370 = glam_release!(__frontier_2280_use_dense_2370, glam_args)
                        ___frontier_2280_alt_2328_stored_2375 = glam_nnz(__frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, 0)
                        __frontier_2280_use_dense_2370 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2280_to_sparse_2376 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_to_sparse_2376, __frontier_2280_use_dense_2370, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_a8d2359e99b642afa2279492688f21ce(___frontier_2280_alt_2328_stored_2375, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_use_dense_2370, __frontier_2280_to_sparse_2376)
                        ___frontier_2280_alt_2328_stored_2375 = glam_release!(___frontier_2280_alt_2328_stored_2375, glam_args)
                        if __frontier_2280_to_sparse_2376[]
                            __frontier_2280_to_sparse_2376 = glam_release!(__frontier_2280_to_sparse_2376, glam_args)
                            _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                            _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2280_alt_2328, 0), ))
                            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2370, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_99172875c35e4fecb39b54ee1b1173d9(__frontier_2280_alt_2328, __G_T_2288_stored_2292, __frontier_2280_use_dense_2370, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_2280, finch_size(__frontier_2280_alt_2328, 0))
                        else
                            __frontier_2280_to_sparse_2376 = glam_release!(__frontier_2280_to_sparse_2376, glam_args)
                        end
                    else
                        _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                        _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2370, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_643374788d554f09995b7d62d761e277(frontier, G, _unvisited_alt_2305, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2370, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _unvisited_in_dense_2307, level, level_idx, unvisited, _frontier_2280, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2280_in_dense_2330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_375c375960f14add9e96d82d12d7a07c(__frontier_2280_use_dense_2370, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_in_dense_2330)
                    __frontier_2280_use_dense_2370 = glam_release!(__frontier_2280_use_dense_2370, glam_args)
                else
                    _push_pull_condition_2295 = glam_release!(_push_pull_condition_2295, glam_args)
                    __unvisited_alt_2305_stored_2378 = glam_dimension_size(_unvisited_alt_2305, 0)
                    _frontier_stored_2379 = glam_dimension_size(frontier, 0)
                    __G_T_2288_stored_2380 = glam_dimension_size(_G_T_2288, 1)
                    __frontier_2280_est_2381 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2280_use_dense_2377 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2377, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_6d6d301d9ace4f15984b849dd847d833(_G_T_2288, __unvisited_alt_2305_stored_2378, _frontier_stored_2379, __G_T_2288_stored_2380, frontier, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, level, level_idx, unvisited, __frontier_2280_est_2381, __frontier_2280_use_dense_2377)
                    __G_T_2288_stored_2380 = glam_release!(__G_T_2288_stored_2380, glam_args)
                    __frontier_2280_est_2381 = glam_release!(__frontier_2280_est_2381, glam_args)
                    __unvisited_alt_2305_stored_2378 = glam_release!(__unvisited_alt_2305_stored_2378, glam_args)
                    _frontier_stored_2379 = glam_release!(_frontier_stored_2379, glam_args)
                    if __frontier_2280_use_dense_2377[]
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_release!(___frontier_2280_alt_2328_nnz_count_2331, glam_args)
                        __frontier_2280_alt_2328 = glam_release!(__frontier_2280_alt_2328, glam_args)
                        __frontier_2280_alt_2328 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2288, 0), ))
                        ___frontier_2280_alt_2328_nnz_count_2331 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_5490 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ___frontier_2280_alt_2328_nnz_count_2331, ) = kernel_405802c5b0f6478eab52520a64d86d12(frontier, _G_T_2288, _unvisited_alt_2305, __G_T_2288_stored_2292, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_in_dense_2307, G, level, level_idx, unvisited, __frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, _short_circuit_5490, finch_size(frontier, 0), finch_size(_G_T_2288, 0))
                        __frontier_2280_use_dense_2377 = glam_release!(__frontier_2280_use_dense_2377, glam_args)
                        _short_circuit_5490 = glam_release!(_short_circuit_5490, glam_args)
                        ___frontier_2280_alt_2328_stored_2382 = glam_nnz(__frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, 0)
                        __frontier_2280_use_dense_2377 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2280_to_sparse_2383 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_to_sparse_2383, __frontier_2280_use_dense_2377, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_a8d2359e99b642afa2279492688f21ce(___frontier_2280_alt_2328_stored_2382, __frontier_2280_alt_2328, __G_T_2288_stored_2292, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_use_dense_2377, __frontier_2280_to_sparse_2383)
                        ___frontier_2280_alt_2328_stored_2382 = glam_release!(___frontier_2280_alt_2328_stored_2382, glam_args)
                        if __frontier_2280_to_sparse_2383[]
                            __frontier_2280_to_sparse_2383 = glam_release!(__frontier_2280_to_sparse_2383, glam_args)
                            _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                            _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2280_alt_2328, 0), ))
                            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2377, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_99172875c35e4fecb39b54ee1b1173d9(__frontier_2280_alt_2328, __G_T_2288_stored_2292, __frontier_2280_use_dense_2377, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_2280, finch_size(__frontier_2280_alt_2328, 0))
                        else
                            __frontier_2280_to_sparse_2383 = glam_release!(__frontier_2280_to_sparse_2383, glam_args)
                        end
                    else
                        _frontier_2280 = glam_release!(_frontier_2280, glam_args)
                        _frontier_2280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2288, 0), ))
                        _short_circuit_5534 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2377, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_8be5818ec6fb4bba905438a87f4cbaa7(frontier, _G_T_2288, _unvisited_alt_2305, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_use_dense_2377, _G_stored_2290, _frontier_alt_2296, _unvisited_in_dense_2307, G, level, level_idx, unvisited, _frontier_2280, _short_circuit_5534, finch_size(frontier, 0), finch_size(_G_T_2288, 0))
                        _short_circuit_5534 = glam_release!(_short_circuit_5534, glam_args)
                    end
                    __frontier_2280_in_dense_2330 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_375c375960f14add9e96d82d12d7a07c(__frontier_2280_use_dense_2377, __G_T_2288_stored_2292, __frontier_2280_alt_2328, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_2280_in_dense_2330)
                    __frontier_2280_use_dense_2377 = glam_release!(__frontier_2280_use_dense_2377, glam_args)
                end
            end
        end
        if __frontier_2280_in_dense_2330[]
            __frontier_2280_stored_2301 = glam_nnz(__frontier_2280_alt_2328, ___frontier_2280_alt_2328_nnz_count_2331, 0)
            _frontier_est_2302 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2300 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_f7479143d33042d59fc501be41ebcc63(__frontier_2280_stored_2301, _frontier_alt_2296, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_est_2302, _frontier_use_dense_2300)
            __frontier_2280_stored_2301 = glam_release!(__frontier_2280_stored_2301, glam_args)
            _frontier_est_2302 = glam_release!(_frontier_est_2302, glam_args)
            if _frontier_use_dense_2300[]
                __frontier_alt_2296_nnz_count_2299 = glam_release!(__frontier_alt_2296_nnz_count_2299, glam_args)
                _frontier_alt_2296 = glam_release!(_frontier_alt_2296, glam_args)
                _frontier_alt_2296 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_2280_alt_2328, 0), ))
                __frontier_alt_2296_nnz_count_2299 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_alt_2296_nnz_count_2299, ) = kernel_442c574496804ee2b1791f1835a81940(__frontier_2280_alt_2328, __G_T_2288_stored_2292, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_alt_2296, __frontier_alt_2296_nnz_count_2299, finch_size(__frontier_2280_alt_2328, 0))
                _frontier_use_dense_2300 = glam_release!(_frontier_use_dense_2300, glam_args)
                __frontier_alt_2296_stored_2303 = glam_nnz(_frontier_alt_2296, __frontier_alt_2296_nnz_count_2299, 0)
                _frontier_use_dense_2300 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2304 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_to_sparse_2304, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_f507619e0ae843f2b5435fc6627aacdc(__frontier_alt_2296_stored_2303, _frontier_alt_2296, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2300, _frontier_to_sparse_2304)
                __frontier_alt_2296_stored_2303 = glam_release!(__frontier_alt_2296_stored_2303, glam_args)
                if _frontier_to_sparse_2304[]
                    _frontier_to_sparse_2304 = glam_release!(_frontier_to_sparse_2304, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2280_alt_2328, 0), ))
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_b85c39b5b5db47dd8df9a929acdda918(__frontier_2280_alt_2328, __G_T_2288_stored_2292, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2280_alt_2328, 0))
                else
                    _frontier_to_sparse_2304 = glam_release!(_frontier_to_sparse_2304, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2280_alt_2328, 0), ))
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_b85c39b5b5db47dd8df9a929acdda918(__frontier_2280_alt_2328, __G_T_2288_stored_2292, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2280_alt_2328, 0))
            end
        else
            __frontier_2280_stored_2301 = glam_dimension_size(_frontier_2280, 0)
            _frontier_est_2302 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2300 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_f7479143d33042d59fc501be41ebcc63(__frontier_2280_stored_2301, _frontier_alt_2296, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_est_2302, _frontier_use_dense_2300)
            __frontier_2280_stored_2301 = glam_release!(__frontier_2280_stored_2301, glam_args)
            _frontier_est_2302 = glam_release!(_frontier_est_2302, glam_args)
            if _frontier_use_dense_2300[]
                __frontier_alt_2296_nnz_count_2299 = glam_release!(__frontier_alt_2296_nnz_count_2299, glam_args)
                _frontier_alt_2296 = glam_release!(_frontier_alt_2296, glam_args)
                _frontier_alt_2296 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_2280, 0), ))
                __frontier_alt_2296_nnz_count_2299 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, __frontier_alt_2296_nnz_count_2299, ) = kernel_bae64bc03f2d4d4bba911c6622be63f6(_frontier_2280, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_alt_2296, __frontier_alt_2296_nnz_count_2299, finch_size(_frontier_2280, 0))
                _frontier_use_dense_2300 = glam_release!(_frontier_use_dense_2300, glam_args)
                __frontier_alt_2296_stored_2303 = glam_nnz(_frontier_alt_2296, __frontier_alt_2296_nnz_count_2299, 0)
                _frontier_use_dense_2300 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2304 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_to_sparse_2304, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_f507619e0ae843f2b5435fc6627aacdc(__frontier_alt_2296_stored_2303, _frontier_alt_2296, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2300, _frontier_to_sparse_2304)
                __frontier_alt_2296_stored_2303 = glam_release!(__frontier_alt_2296_stored_2303, glam_args)
                if _frontier_to_sparse_2304[]
                    _frontier_to_sparse_2304 = glam_release!(_frontier_to_sparse_2304, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_2296, 0), ))
                    (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_7cf4ec9188744d4f82a37ea8af1dc9de(_frontier_alt_2296, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_2296, 0))
                else
                    _frontier_to_sparse_2304 = glam_release!(_frontier_to_sparse_2304, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_2280, 0), ))
                (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_9a56dbf2fe19477ebd919138de6558a9(_frontier_2280, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_alt_2296, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, level, level_idx, unvisited, frontier, finch_size(_frontier_2280, 0))
            end
        end
        _frontier_in_dense_2298 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_in_dense_2298, _frontier_use_dense_2300, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, ) = kernel_1faf8aa57511459b9b280ba6b334f84e(_frontier_use_dense_2300, level_idx, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, unvisited, _frontier_in_dense_2298)
        if _frontier_use_dense_2300[]
            _frontier_use_dense_2300 = glam_release!(_frontier_use_dense_2300, glam_args)
            __frontier_alt_2296_stored_2385 = glam_nnz(_frontier_alt_2296, __frontier_alt_2296_nnz_count_2299, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_in_dense_2298, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_db738803a3fa4061bb5f2261059062b1(__frontier_alt_2296_stored_2385, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_in_dense_2298, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_2296_stored_2385 = glam_release!(__frontier_alt_2296_stored_2385, glam_args)
        else
            _frontier_use_dense_2300 = glam_release!(_frontier_use_dense_2300, glam_args)
            _frontier_stored_2386 = glam_dimension_size(frontier, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_in_dense_2298, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_db738803a3fa4061bb5f2261059062b1(_frontier_stored_2386, __G_T_2288_stored_2292, __frontier_2280_alt_2328, __frontier_2280_in_dense_2330, _G_T_2288, _G_stored_2290, _frontier_2280, _frontier_alt_2296, _frontier_in_dense_2298, _unvisited_alt_2305, _unvisited_in_dense_2307, G, frontier, level, level_idx, unvisited, nonempty)
            _frontier_stored_2386 = glam_release!(_frontier_stored_2386, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_2280_alt_2328_nnz_count_2331 = glam_release!(___frontier_2280_alt_2328_nnz_count_2331, glam_args)
    __G_T_2288_stored_2292 = glam_release!(__G_T_2288_stored_2292, glam_args)
    __frontier_2280_alt_2328 = glam_release!(__frontier_2280_alt_2328, glam_args)
    __frontier_alt_2296_nnz_count_2299 = glam_release!(__frontier_alt_2296_nnz_count_2299, glam_args)
    _G_T_2288 = glam_release!(_G_T_2288, glam_args)
    _G_stored_2290 = glam_release!(_G_stored_2290, glam_args)
    _frontier_2280 = glam_release!(_frontier_2280, glam_args)
    _frontier_alt_2296 = glam_release!(_frontier_alt_2296, glam_args)
    _unvisited_alt_2305 = glam_release!(_unvisited_alt_2305, glam_args)
    _unvisited_nnz_count_2308 = glam_release!(_unvisited_nnz_count_2308, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_2298[]
        _frontier_in_dense_2298 = glam_release!(_frontier_in_dense_2298, glam_args)
    else
        _frontier_in_dense_2298 = glam_release!(_frontier_in_dense_2298, glam_args)
    end
    _unvisited_in_alt_2327 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_2280_in_dense_2330, _unvisited_in_alt_2327, level, ) = kernel_4fba844a04cc489e81ece0aac2c7ab40(_unvisited_in_dense_2307, __frontier_2280_in_dense_2330, level, _unvisited_in_alt_2327)
    _unvisited_in_dense_2307 = glam_release!(_unvisited_in_dense_2307, glam_args)
    if _unvisited_in_alt_2327[]
        _unvisited_in_alt_2327 = glam_release!(_unvisited_in_alt_2327, glam_args)
    else
        _unvisited_in_alt_2327 = glam_release!(_unvisited_in_alt_2327, glam_args)
    end
    if __frontier_2280_in_dense_2330[]
        __frontier_2280_in_dense_2330 = glam_release!(__frontier_2280_in_dense_2330, glam_args)
    else
        __frontier_2280_in_dense_2330 = glam_release!(__frontier_2280_in_dense_2330, glam_args)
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
