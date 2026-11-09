module Glam_multi_source_sssp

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1744 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1745 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1744, #init_arg#1745, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_b734cb21634d443498f7304503808e98_scalars(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

function kernel_b734cb21634d443498f7304503808e98(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_b734cb21634d443498f7304503808e98_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#1778 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#1779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#1779, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{true, Bool}(true)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_b7fa3d0dbcfc459bbc603eaf33f8e084_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v3 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                v3[v15,v14] <<Finch.initwrite(Inf)>>= ifelse(v0[v15,v14],0.0,Inf)
            end
        end
        v4 .= true
        for v16 = 1:v8
            for v17 = 1:v9
                v4[] &= (0 <= v1[v17,v16])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v3,v2,v1
    end
end)

function kernel_b7fa3d0dbcfc459bbc603eaf33f8e084(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{true, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_b7fa3d0dbcfc459bbc603eaf33f8e084_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#1749 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1750 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#1746, #init_arg#1749, #init_arg#1750, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_a231dbe7a3e24c058b8e1aa9eb880506_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v2[] := 2.0
        v3 .= Inf
        for v10 = 1:v6
            for v11 = 1:v7
                v3[] <<min>>= v0[v11,v10]
            end
        end
        v4[] := finch_size(v0,0)
        v5[] := finch_size(v0,1)
        return v2,v4,v5,v3,v0,v1
    end
end)

function kernel_a231dbe7a3e24c058b8e1aa9eb880506(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_a231dbe7a3e24c058b8e1aa9eb880506_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#1748 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#1757 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#1777 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#1748, #condition#1777, #delta#1746, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{true, Bool}(true)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_3b4750f9450d45ae8b06b027526cf905_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= true
        for v13 = 1:v7
            for v14 = 1:v8
                let v15 = v0[v14,v13]
                    v5[] &= Finch.or(isequal(v15,Inf),!((v1[] <= v15)))
                end
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v5[]
        return v2,v6,v1,v3,v4,v0
    end
end)

function kernel_3b4750f9450d45ae8b06b027526cf905(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{true, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_3b4750f9450d45ae8b06b027526cf905_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#1748 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1763 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1764 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#1748, #delta#1746, #init_arg#1763, #init_arg#1764, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_ee1d827a41754be693455ff729d3ef98_scalars(v0,v1,v2,v3,v4,v5,v6)
        v5[] := finch_size(v0,0)
        v6[] := finch_size(v0,1)
        return v1,v2,v5,v6,v3,v0,v4
    end
end)

function kernel_ee1d827a41754be693455ff729d3ef98(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_ee1d827a41754be693455ff729d3ef98_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 5
# arguments: #D_bucket#1748 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#1762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#1759 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1765 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1790 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1791 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_reached#1762, #bucket#1758, #condition#1765, #delta#1746, #init_arg#1790, #init_arg#1791, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_0d46a426e160429387df8534cda2fabb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v6,v8,v2,v9,v10,v3,v4,v5
    end
end)

function kernel_0d46a426e160429387df8534cda2fabb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_0d46a426e160429387df8534cda2fabb_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 6
# arguments: #D_reached#1762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1765 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1792 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1793 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#1781, #bucket#1758, #condition#1765, #delta#1746, #init_arg#1792, #init_arg#1793, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_0d1e72a314234dfea86786cba8a7df03_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v1,v2,v3,v4,v8,v9,v5,v6,v7
    end
end)

function kernel_0d1e72a314234dfea86786cba8a7df03(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_0d1e72a314234dfea86786cba8a7df03_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1765 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1807 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1808 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#1762_new#1788, #bucket#1758, #condition#1765, #delta#1746, #init_arg#1807, #init_arg#1808, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_b155ca750347482c8ebce7661b341d33_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v1,v2,v3,v4,v8,v9,v5,v6,v7
    end
end)

function kernel_b155ca750347482c8ebce7661b341d33(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_b155ca750347482c8ebce7661b341d33_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 8
# arguments: ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1765 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1820 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1821 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#1762_new#1788, ##active#1781_alt#1806, #bucket#1758, #condition#1765, #delta#1746, #init_arg#1820, #init_arg#1821, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_3904a9fca94d488bab5255e443ba5a53_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v0,v1,v2,v3,v4,v8,v9,v5,v6,v7
    end
end)

function kernel_3904a9fca94d488bab5255e443ba5a53(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_3904a9fca94d488bab5255e443ba5a53_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#1789 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1781_in_dense#1809 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1781_nnz_count#1810 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_in_dense#1809, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #changed#1789, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G, ##active#1781_nnz_count#1810
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_eed6505168ab441eb05c7893e3a75673_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v10[] := (v0[] + (v1[] * v2[]))
        v11[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        v17 .= 0
        v13 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                let v34 = v3[v33,v32]
                    v12[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v34 >= v10[]),(v34 < v11[])),v34,Inf)
                    v17[] += !isequal(ifelse(Finch.and((v34 >= v10[]),(v34 < v11[])),v34,Inf),Inf)
                    v13[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v34 >= v10[]),(v34 < v11[])),v34,Inf)
                end
            end
        end
        v14[] := true
        v15[] := true
        v16[] := true
        return v4,v16,v13,v5,v6,v15,v7,v8,v12,v1,v14,v2,v11,v10,v0,v3,v9,v17
    end
end)

function kernel_eed6505168ab441eb05c7893e3a75673(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_results = kernel_eed6505168ab441eb05c7893e3a75673_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: ##active#1781_stored#1825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1781_stored#1826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_est#1828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1762_new#1788_use_dense#1824 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_use_dense#1824, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b4d5189de338430faca3365a043f78af_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(((max(v0[],1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v17[] := (v16[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v17,v6,v4,v7,v3,v8,v9,v10,v11,v12,v13,v14,v15,v2
    end
end)

function kernel_b4d5189de338430faca3365a043f78af(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_b4d5189de338430faca3365a043f78af_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_nnz_count#1823 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1762_new#1788_alt#1819, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G, ###D_reached#1762_new#1788_nnz_count#1823
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_0d7ca86dc6344ad6a95b03f1db092a17_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v13 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            v13[v32,v29] <<min>>= (v31 + v1[v32,v30])
                        end
                    end
                end
            end
        end
        v14 .= 0
        for v33 = 1:v15
            for v34 = 1:v18
                v14[] += !isequal(v13[v34,v33],Inf)
            end
        end
        return v2,v3,v13,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

function kernel_0d7ca86dc6344ad6a95b03f1db092a17(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_0d7ca86dc6344ad6a95b03f1db092a17_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 12
# arguments: ###D_reached#1762_new#1788_stored#1829 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1762_new#1788_stored#1830 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_use_dense#1824 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1762_new#1788_to_sparse#1831 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_to_sparse#1831, ###D_reached#1762_new#1788_use_dense#1824, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f6923f2be1634b058808d47b48678dc4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v3,v17,v16,v4,v2,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_f6923f2be1634b058808d47b48678dc4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_f6923f2be1634b058808d47b48678dc4_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 13
# arguments: ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_use_dense#1824 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_use_dense#1824, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_b6e5da2df8f2426fa0a428213ecb199f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        v14[v30,v29] <<Finch.initwrite(Inf)>>= v31
                    end
                end
            end
        end
        return v14,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_b6e5da2df8f2426fa0a428213ecb199f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_results = kernel_b6e5da2df8f2426fa0a428213ecb199f_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 14
# arguments: #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_use_dense#1824 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_use_dense#1824, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_dc0d4a39f5c749ecac61eb2214eb0f32_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            let v33 = v1[v32,v30]
                                if !isequal((v31 + v33),Inf)
                                    v14[v32,v29] <<min>>= (v31 + v33)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v14,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v1
    end
end)

function kernel_dc0d4a39f5c749ecac61eb2214eb0f32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_dc0d4a39f5c749ecac61eb2214eb0f32_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 15
# arguments: ###D_reached#1762_new#1788_use_dense#1824 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3ce5c26cf16343d0ad5b2635c082226d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_3ce5c26cf16343d0ad5b2635c082226d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_3ce5c26cf16343d0ad5b2635c082226d_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 16
# arguments: ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#1781_alt#1806_stored#1833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_est#1835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1762_new#1788_use_dense#1832 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_use_dense#1832, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6a6325517e434c7f81ea2ef3a775cb67_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(((max(finch_size(v0,0),1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v16[] := (v15[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v16,v6,v4,v0,v7,v3,v8,v9,v10,v11,v12,v13,v14,v2
    end
end)

function kernel_6a6325517e434c7f81ea2ef3a775cb67(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_6a6325517e434c7f81ea2ef3a775cb67_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 17
# arguments: ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_nnz_count#1823 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1762_new#1788_alt#1819, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G, ###D_reached#1762_new#1788_nnz_count#1823
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d503334145624f3d894bd07971435dd4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v13 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            v13[v32,v29] <<min>>= (v31 + v1[v32,v30])
                        end
                    end
                end
            end
        end
        v14 .= 0
        for v33 = 1:v15
            for v34 = 1:v18
                v14[] += !isequal(v13[v34,v33],Inf)
            end
        end
        return v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

function kernel_d503334145624f3d894bd07971435dd4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_d503334145624f3d894bd07971435dd4_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 18
# arguments: ###D_reached#1762_new#1788_stored#1836 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1762_new#1788_stored#1837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_use_dense#1832 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1762_new#1788_to_sparse#1838 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_to_sparse#1838, ###D_reached#1762_new#1788_use_dense#1832, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
# reuses kernel_f6923f2be1634b058808d47b48678dc4

# block kernel 19
# arguments: ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_use_dense#1832 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_use_dense#1832, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
# reuses kernel_b6e5da2df8f2426fa0a428213ecb199f

# block kernel 20
# arguments: ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_use_dense#1832 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_use_dense#1832, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_dd09ca70b4ba4f70bea1bf141a82c7fe_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            let v33 = v1[v32,v30]
                                if !isequal((v31 + v33),Inf)
                                    v14[v32,v29] <<min>>= (v31 + v33)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v14,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

function kernel_dd09ca70b4ba4f70bea1bf141a82c7fe(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_dd09ca70b4ba4f70bea1bf141a82c7fe_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: ###D_reached#1762_new#1788_use_dense#1832 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
# reuses kernel_3ce5c26cf16343d0ad5b2635c082226d

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_f6061959c4494e11b06367aaf1fb49c1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_f6061959c4494e11b06367aaf1fb49c1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_f6061959c4494e11b06367aaf1fb49c1_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 23
# arguments: ###D_reached#1762_new#1788_stored#1812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1762_new#1788_stored#1813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_est#1814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1781_use_dense#1811 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_use_dense#1811, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_20503721c8ca4938a75393d9201524cb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(finch_size(v2,0) * finch_size(v2,1)))
        v18[] := (v17[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v18,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_20503721c8ca4938a75393d9201524cb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_20503721c8ca4938a75393d9201524cb_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 24
# arguments: ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_nnz_count#1810 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G, ##active#1781_nnz_count#1810
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_5a3bfa75daa1489997362d3d9b9a656f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        v15 .= 0
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            v14[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            v15[] += !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

function kernel_5a3bfa75daa1489997362d3d9b9a656f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_5a3bfa75daa1489997362d3d9b9a656f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 25
# arguments: ##active#1781_stored#1815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1781_stored#1816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_use_dense#1811 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1781_to_sparse#1817 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_to_sparse#1817, ##active#1781_use_dense#1811, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e2ae41a3b33141d4ae7232992a7dc9bd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v3,v4,v5,v6,v7,v18,v17,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_e2ae41a3b33141d4ae7232992a7dc9bd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_e2ae41a3b33141d4ae7232992a7dc9bd_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 26
# arguments: #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_use_dense#1811 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_use_dense#1811, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_64bed1126fed4e80bf40e81aeeb4916b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v0[v31,v30]
                    if !isequal(v32,Inf)
                        v15[v31,v30] <<Finch.initwrite(Inf)>>= v32
                    end
                end
            end
        end
        return v1,v2,v3,v4,v15,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_64bed1126fed4e80bf40e81aeeb4916b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_64bed1126fed4e80bf40e81aeeb4916b_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 27
# arguments: ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1781_use_dense#1811 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_use_dense#1811, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_e46b46bbaab448958e1825737d5346eb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            if !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                                v15[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

function kernel_e46b46bbaab448958e1825737d5346eb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_e46b46bbaab448958e1825737d5346eb_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_bbe38479558e471e9954ac89a18472b4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_bbe38479558e471e9954ac89a18472b4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_bbe38479558e471e9954ac89a18472b4_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 29
# arguments: ###D_reached#1762_new#1788_stored#1812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1762_new#1788_stored#1813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_est#1814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1781_use_dense#1811 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_use_dense#1811, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
# reuses kernel_20503721c8ca4938a75393d9201524cb

# block kernel 30
# arguments: ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_nnz_count#1810 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G, ##active#1781_nnz_count#1810
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_ce15b78d157f466ab7913c79ceec5f3b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        v15 .= 0
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            v14[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            v15[] += !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

function kernel_ce15b78d157f466ab7913c79ceec5f3b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_ce15b78d157f466ab7913c79ceec5f3b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 31
# arguments: ##active#1781_stored#1815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1781_stored#1816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_use_dense#1811 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1781_to_sparse#1817 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_to_sparse#1817, ##active#1781_use_dense#1811, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
# reuses kernel_e2ae41a3b33141d4ae7232992a7dc9bd

# block kernel 32
# arguments: #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_use_dense#1811 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_use_dense#1811, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
# reuses kernel_64bed1126fed4e80bf40e81aeeb4916b

# block kernel 33
# arguments: ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_use_dense#1811 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_use_dense#1811, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_b4ae46b305b1463f81ba76cad6bb1e77_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            if !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                                v15[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

function kernel_b4ae46b305b1463f81ba76cad6bb1e77(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_b4ae46b305b1463f81ba76cad6bb1e77_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 34
# arguments: ##active#1781_use_dense#1811 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_in_dense#1809 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_in_dense#1809, ##active#1781_use_dense#1811, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_866c336508954ebc90c0f2f38910cfe6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_866c336508954ebc90c0f2f38910cfe6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_866c336508954ebc90c0f2f38910cfe6_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 35
# arguments: #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_in_dense#1809 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_in_dense#1809, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #changed#1789, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_406bbc79979e4e018e361d6a9f1dc78e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v31 = 1:v17
            for v32 = 1:v18
                let v33 = v1[v32,v31]
                    let v34 = v0[v32,v31]
                        if !isequal(v34,Inf)
                            v4[v32,v31] := ifelse(Finch.and((v33 >= v2[]),(v33 < v3[])),v33,Inf)
                        end
                        v16[] |= !isequal(v34,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v10,v11,v0,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

function kernel_406bbc79979e4e018e361d6a9f1dc78e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_406bbc79979e4e018e361d6a9f1dc78e_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 36
# arguments: ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1748_prev#1780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_in_dense#1809 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1781 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_bucket#1748_prev#1780, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_in_dense#1809, #G_stored#1827, #G_stored#1834, #active#1781, #bucket#1758, #changed#1789, #delta#1746, #hi#1761, #lo#1760, #start#1747, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_7b774310ab2b48bca7103211eaf6f5d9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v31 = 1:v17
            for v32 = 1:v18
                let v33 = v1[v32,v31]
                    let v34 = v0[v32,v31]
                        if !isequal(v34,Inf)
                            v4[v32,v31] := ifelse(Finch.and((v33 >= v2[]),(v33 < v3[])),v33,Inf)
                        end
                        v16[] |= !isequal(v34,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v0,v8,v9,v10,v11,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

function kernel_7b774310ab2b48bca7103211eaf6f5d9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_7b774310ab2b48bca7103211eaf6f5d9_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 37
# arguments: ##active#1781_in_dense#1809 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_in_alt#1818 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_dense#1822, ##D_reached#1762_new#1788, ##active#1781_alt#1806, ##active#1781_in_alt#1818, #G_stored#1827, #G_stored#1834, #bucket#1758, #delta#1746, #start#1747, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{Inf, Float64}(Inf)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a8b29e43503942a58b6d91dca0ab5fe5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_a8b29e43503942a58b6d91dca0ab5fe5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_a8b29e43503942a58b6d91dca0ab5fe5_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 38
# arguments: ###D_reached#1762_new#1788_in_dense#1822 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_in_alt#1839 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ###D_reached#1762_new#1788_in_alt#1839, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #bucket#1758, #delta#1746, #start#1747, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{Inf, Float64}(Inf)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3aadba32b3b943e3ab9b395a1dd55c08_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_3aadba32b3b943e3ab9b395a1dd55c08(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_3aadba32b3b943e3ab9b395a1dd55c08_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 39
# arguments: ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1762_new#1788_nnz_count#1823 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1762_new#1788_alt#1819, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #bucket#1758, #delta#1746, #start#1747, D, G, ###D_reached#1762_new#1788_nnz_count#1823
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{Inf, Float64}(Inf)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_837e895d31ce432daa5f5c31b7445cbc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v21 = 1:v11
            for v22 = 1:v12
                let v23 = v0[v22,v21]
                    v9[v22,v21] <<Finch.initwrite(Inf)>>= v23
                    v10[] += !isequal(v23,Inf)
                end
            end
        end
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8,v10
    end
end)

function kernel_837e895d31ce432daa5f5c31b7445cbc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_837e895d31ce432daa5f5c31b7445cbc_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 40
# arguments: #bucket#1758 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1762_new#1788_alt#1819 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1762_new#1788 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1781_alt#1806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#1759 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1765 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1762_new#1788_alt#1819, ##D_reached#1762_new#1788, ##active#1781_alt#1806, #G_stored#1827, #G_stored#1834, #bucket#1758, #condition#1765, #delta#1746, #start#1747, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{Inf, Float64}(Inf)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_31da9b624999474ea5f887b669a017ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v0[] += 1
        v10 .= 0
        for v22 = 1:v12
            for v23 = 1:v13
                let v24 = v1[v23,v22]
                    v10[] += Finch.and((v24 >= (v2[] + (v0[] * v3[]))),!isequal(v24,Inf))
                end
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v4,v5,v6,v7,v8,v0,v11,v3,v2,v1,v9
    end
end)

function kernel_31da9b624999474ea5f887b669a017ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_31da9b624999474ea5f887b669a017ff_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 41
# arguments: #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#1748 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1771 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1772 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#1748, #G_H#1754, #G_L#1751, #delta#1746, #init_arg#1771, #init_arg#1772, #start#1747, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_9ced3d3f0d1a4bd3a581f2d676453dd4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v5 .= Inf
        v6 .= Inf
        for v19 = 1:v9
            for v20 = 1:v10
                let v21 = v1[v20,v19]
                    if !isequal(ifelse(!((v0[] <= v21)),v21,Inf),Inf)
                        v5[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v21)),v21,Inf)
                    end
                    if !isequal(ifelse((v0[] <= v21),v21,Inf),Inf)
                        v6[v20,v19] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v21),v21,Inf)
                    end
                end
            end
        end
        v7[] := finch_size(v2,0)
        v8[] := finch_size(v2,1)
        return v3,v6,v5,v0,v7,v8,v4,v2
    end
end)

function kernel_9ced3d3f0d1a4bd3a581f2d676453dd4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_9ced3d3f0d1a4bd3a581f2d676453dd4_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 42
# arguments: #D_bucket#1748 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#1770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#1767 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1776 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1796 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1797 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_reached#1770, #G_H#1754, #G_L#1751, #bucket#1766, #condition#1776, #delta#1746, #init_arg#1796, #init_arg#1797, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_2edfec5c7ab54a789fc26504b4f523bb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v1,v2,v3,v7,v9,v4,v10,v11,v5,v6
    end
end)

function kernel_2edfec5c7ab54a789fc26504b4f523bb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_2edfec5c7ab54a789fc26504b4f523bb_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 43
# arguments: #D_reached#1770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1776 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1798 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1799 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #condition#1776, #delta#1746, #init_arg#1798, #init_arg#1799, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_712f7147f6ac44c0b8787f3680b7c7cc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v9,v10,v7,v8
    end
end)

function kernel_712f7147f6ac44c0b8787f3680b7c7cc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_712f7147f6ac44c0b8787f3680b7c7cc_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 44
# arguments: #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1776 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1841 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1842 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#1770_new#1794, #G_H#1754, #G_L#1751, #bucket#1766, #condition#1776, #delta#1746, #init_arg#1841, #init_arg#1842, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_7cc911fc67814fe08359a955ff574283_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v9,v10,v7,v8
    end
end)

function kernel_7cc911fc67814fe08359a955ff574283(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_7cc911fc67814fe08359a955ff574283_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 45
# arguments: ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1776 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1854 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1855 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#1770_new#1794, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #bucket#1766, #condition#1776, #delta#1746, #init_arg#1854, #init_arg#1855, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_0a8810e207a445e88fde3ee16865433f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v0,v1,v2,v3,v4,v5,v6,v9,v10,v7,v8
    end
end)

function kernel_0a8810e207a445e88fde3ee16865433f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_0a8810e207a445e88fde3ee16865433f_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 46
# arguments: #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#1795 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1783_in_dense#1843 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1783_nnz_count#1844 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_in_dense#1843, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #changed#1795, #delta#1746, #hi#1769, #lo#1768, #start#1747, D, ##active#1783_nnz_count#1844
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_2de55f8cf58f4a59a8999ca34f6f204b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v11[] := (v0[] + (v1[] * v2[]))
        v12[] := (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        v18 .= 0
        v14 .= Inf
        for v35 = 1:v19
            for v36 = 1:v20
                let v37 = v3[v36,v35]
                    v13[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v11[]),(v37 < v12[])),v37,Inf)
                    v18[] += !isequal(ifelse(Finch.and((v37 >= v11[]),(v37 < v12[])),v37,Inf),Inf)
                    v14[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v11[]),(v37 < v12[])),v37,Inf)
                end
            end
        end
        v15[] := true
        v16[] := true
        v17[] := true
        return v4,v17,v14,v5,v6,v7,v8,v16,v9,v10,v13,v1,v15,v2,v12,v11,v0,v3,v18
    end
end)

function kernel_2de55f8cf58f4a59a8999ca34f6f204b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_results = kernel_2de55f8cf58f4a59a8999ca34f6f204b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 47
# arguments: ##active#1783_stored#1859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_stored#1860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_est#1862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1770_new#1794_use_dense#1858 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_use_dense#1858, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_de4372c88dfd46e99ed394b30ccb6ea4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(v0[],1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v18[] := (v17[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v18,v6,v4,v3,v7,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_de4372c88dfd46e99ed394b30ccb6ea4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_de4372c88dfd46e99ed394b30ccb6ea4_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 48
# arguments: #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_nnz_count#1857 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1770_new#1794_alt#1853, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D, ###D_reached#1770_new#1794_nnz_count#1857
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_6ee8fdce4ca54c03b0ba37f14b73dc60_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            v14[v35,v32] <<min>>= (v34 + v1[v35,v33])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],Inf)
            end
        end
        return v2,v3,v14,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_6ee8fdce4ca54c03b0ba37f14b73dc60(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_6ee8fdce4ca54c03b0ba37f14b73dc60_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 49
# arguments: ###D_reached#1770_new#1794_stored#1863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1770_new#1794_stored#1864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_use_dense#1858 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1770_new#1794_to_sparse#1865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_to_sparse#1865, ###D_reached#1770_new#1794_use_dense#1858, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4979f1bb1de14a1b9f80353cdddb7182_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v3,v18,v17,v4,v2,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_4979f1bb1de14a1b9f80353cdddb7182(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_4979f1bb1de14a1b9f80353cdddb7182_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 50
# arguments: ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_use_dense#1858 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_use_dense#1858, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_758d2bd3a4c3439fbd82acccfcc207ca_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        v15[v33,v32] <<Finch.initwrite(Inf)>>= v34
                    end
                end
            end
        end
        return v15,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_758d2bd3a4c3439fbd82acccfcc207ca(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_758d2bd3a4c3439fbd82acccfcc207ca_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 51
# arguments: #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_use_dense#1858 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_use_dense#1858, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_74e2bf7b240949aa850ee677b189b263_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            let v36 = v1[v35,v33]
                                if !isequal((v34 + v36),Inf)
                                    v15[v35,v32] <<min>>= (v34 + v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v7,v8,v1,v0,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_74e2bf7b240949aa850ee677b189b263(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_74e2bf7b240949aa850ee677b189b263_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 52
# arguments: ###D_reached#1770_new#1794_use_dense#1858 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_eded0864381c4c7fb3ccf4f3a7d7db5d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_eded0864381c4c7fb3ccf4f3a7d7db5d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_eded0864381c4c7fb3ccf4f3a7d7db5d_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 53
# arguments: ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#1783_alt#1840_stored#1867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_est#1869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1770_new#1794_use_dense#1866 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_use_dense#1866, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fa42cc4c905a4412bb908e332302c2b3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(((max(finch_size(v0,0),1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v17[] := (v16[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v17,v6,v4,v7,v3,v0,v8,v2,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_fa42cc4c905a4412bb908e332302c2b3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_fa42cc4c905a4412bb908e332302c2b3_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 54
# arguments: ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_nnz_count#1857 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1770_new#1794_alt#1853, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D, ###D_reached#1770_new#1794_nnz_count#1857
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_53c93fbedd2e493b8d1888bf0c4fb177_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            v14[v35,v32] <<min>>= (v34 + v1[v35,v33])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],Inf)
            end
        end
        return v2,v3,v14,v4,v5,v0,v6,v1,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_53c93fbedd2e493b8d1888bf0c4fb177(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_53c93fbedd2e493b8d1888bf0c4fb177_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 55
# arguments: ###D_reached#1770_new#1794_stored#1870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1770_new#1794_stored#1871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_use_dense#1866 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1770_new#1794_to_sparse#1872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_to_sparse#1872, ###D_reached#1770_new#1794_use_dense#1866, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
# reuses kernel_4979f1bb1de14a1b9f80353cdddb7182

# block kernel 56
# arguments: ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_use_dense#1866 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_use_dense#1866, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
# reuses kernel_758d2bd3a4c3439fbd82acccfcc207ca

# block kernel 57
# arguments: ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_use_dense#1866 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_use_dense#1866, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_565c20296a1f46a1808c930fe6432864_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            let v36 = v1[v35,v33]
                                if !isequal((v34 + v36),Inf)
                                    v15[v35,v32] <<min>>= (v34 + v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v0,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_565c20296a1f46a1808c930fe6432864(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_565c20296a1f46a1808c930fe6432864_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 58
# arguments: ###D_reached#1770_new#1794_use_dense#1866 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
# reuses kernel_eded0864381c4c7fb3ccf4f3a7d7db5d

# block kernel 59
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_b598cb41ba2e4638840bec282535cfb6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_b598cb41ba2e4638840bec282535cfb6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_b598cb41ba2e4638840bec282535cfb6_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 60
# arguments: ###D_reached#1770_new#1794_stored#1846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1770_new#1794_stored#1847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_est#1848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_use_dense#1845 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_use_dense#1845, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_924b3a40c8614a72b4c872f0c5b867ee_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((v0[] * v1[]),(finch_size(v2,0) * finch_size(v2,1)))
        v19[] := (v18[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v8,v9,v19,v10,v11,v2,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_924b3a40c8614a72b4c872f0c5b867ee(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_924b3a40c8614a72b4c872f0c5b867ee_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 61
# arguments: ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_nnz_count#1844 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D, ##active#1783_nnz_count#1844
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_6c831474a97c4cfca007e836d765ffb0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v15[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            v16[] += !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

function kernel_6c831474a97c4cfca007e836d765ffb0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_6c831474a97c4cfca007e836d765ffb0_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 62
# arguments: ##active#1783_stored#1849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_stored#1850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_use_dense#1845 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1783_to_sparse#1851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_to_sparse#1851, ##active#1783_use_dense#1845, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_00416a3080b841c783909b652ac4afbd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v3,v4,v5,v6,v7,v8,v9,v19,v18,v10,v11,v2,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_00416a3080b841c783909b652ac4afbd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_00416a3080b841c783909b652ac4afbd_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 63
# arguments: #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_use_dense#1845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_use_dense#1845, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d36d6a5b37a244cb88516014675a41a4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,Inf)
                        v16[v34,v33] <<Finch.initwrite(Inf)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v16,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_d36d6a5b37a244cb88516014675a41a4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_results = kernel_d36d6a5b37a244cb88516014675a41a4_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 64
# arguments: ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_use_dense#1845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_use_dense#1845, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_0d708c313a8340fc9704e2934f7abd08_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            if !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                                v16[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

function kernel_0d708c313a8340fc9704e2934f7abd08(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_0d708c313a8340fc9704e2934f7abd08_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 65
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_71e398d1a38d4da8a74a44cbb5d07946_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_71e398d1a38d4da8a74a44cbb5d07946(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_71e398d1a38d4da8a74a44cbb5d07946_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 66
# arguments: ###D_reached#1770_new#1794_stored#1846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1770_new#1794_stored#1847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_est#1848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_use_dense#1845 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_use_dense#1845, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
# reuses kernel_924b3a40c8614a72b4c872f0c5b867ee

# block kernel 67
# arguments: ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_nnz_count#1844 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D, ##active#1783_nnz_count#1844
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_eeebc17dd8194420bcb13b125159703d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v15[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            v16[] += !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

function kernel_eeebc17dd8194420bcb13b125159703d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_eeebc17dd8194420bcb13b125159703d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 68
# arguments: ##active#1783_stored#1849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_stored#1850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_use_dense#1845 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1783_to_sparse#1851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_to_sparse#1851, ##active#1783_use_dense#1845, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
# reuses kernel_00416a3080b841c783909b652ac4afbd

# block kernel 69
# arguments: #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_use_dense#1845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_use_dense#1845, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
# reuses kernel_d36d6a5b37a244cb88516014675a41a4

# block kernel 70
# arguments: ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_use_dense#1845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_use_dense#1845, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_4dce76e4d28e4640acfb1e35aaf7855d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            if !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                                v16[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

function kernel_4dce76e4d28e4640acfb1e35aaf7855d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_4dce76e4d28e4640acfb1e35aaf7855d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 71
# arguments: ##active#1783_use_dense#1845 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_in_dense#1843 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_in_dense#1843, ##active#1783_use_dense#1845, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c18c4abfca574c6cbc972762b643f68d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_c18c4abfca574c6cbc972762b643f68d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_c18c4abfca574c6cbc972762b643f68d_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 72
# arguments: #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_in_dense#1843 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#1795 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_in_dense#1843, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #changed#1795, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_1b243e0c5144426b83939030e5ef62ec_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,Inf)
                            v4[v35,v34] := ifelse(Finch.and((v36 >= v2[]),(v36 < v3[])),v36,Inf)
                        end
                        v17[] |= !isequal(v37,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v10,v11,v12,v13,v0,v14,v17,v15,v3,v2,v16,v1
    end
end)

function kernel_1b243e0c5144426b83939030e5ef62ec(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_1b243e0c5144426b83939030e5ef62ec_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 73
# arguments: ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1748_prev#1782 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_in_dense#1843 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#1795 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_bucket#1748_prev#1782, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_in_dense#1843, #G_H#1754, #G_L#1751, #active#1783, #bucket#1766, #changed#1795, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_0b038ca1304944c2be912c21b59be4a4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,Inf)
                            v4[v35,v34] := ifelse(Finch.and((v36 >= v2[]),(v36 < v3[])),v36,Inf)
                        end
                        v17[] |= !isequal(v37,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v0,v10,v11,v12,v13,v14,v17,v15,v3,v2,v16,v1
    end
end)

function kernel_0b038ca1304944c2be912c21b59be4a4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_0b038ca1304944c2be912c21b59be4a4_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 74
# arguments: ##active#1783_in_dense#1843 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1783_in_alt#1852 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_dense#1856, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, ##active#1783_in_alt#1852, #G_H#1754, #G_L#1751, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_403e6973b6354170bb378560ef74e25e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_403e6973b6354170bb378560ef74e25e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_403e6973b6354170bb378560ef74e25e_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 75
# arguments: ###D_reached#1770_new#1794_in_dense#1856 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_in_alt#1873 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ###D_reached#1770_new#1794_in_alt#1873, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_37eaee7a5ede4c0b8c43a43c0988e601_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_37eaee7a5ede4c0b8c43a43c0988e601(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_37eaee7a5ede4c0b8c43a43c0988e601_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 76
# arguments: ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1770_new#1794_nnz_count#1857 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1770_new#1794_alt#1853, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #bucket#1766, #delta#1746, #hi#1769, #lo#1768, #start#1747, D, ###D_reached#1770_new#1794_nnz_count#1857
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{Inf, Float64}(Inf)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_e2f3b7bdb6cd4560a609a671c8628b42_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        v13 .= 0
        for v26 = 1:v14
            for v27 = 1:v15
                let v28 = v0[v27,v26]
                    v12[v27,v26] <<Finch.initwrite(Inf)>>= v28
                    v13[] += !isequal(v28,Inf)
                end
            end
        end
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13
    end
end)

function kernel_e2f3b7bdb6cd4560a609a671c8628b42(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_e2f3b7bdb6cd4560a609a671c8628b42_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 77
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#1768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#1754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1766 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#1747 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1770_new#1794_alt#1853 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1770_new#1794 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1751_stored#1861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1751_stored#1868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1783_alt#1840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#1751 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#1748 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#1773 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#1767 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1776 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1770_new#1794_alt#1853, ##D_reached#1770_new#1794, ##G_L#1751_stored#1861, ##G_L#1751_stored#1868, ##active#1783_alt#1840, #G_H#1754, #G_L#1751, #bucket#1766, #condition#1776, #delta#1746, #start#1747, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_c87db9d2bfb54dceadbbe7d93391c519_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v13 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    v13[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v35 >= v1[]),(v35 < v2[])),v35,Inf)
                end
            end
        end
        v14 .= Inf
        for v36 = 1:v17
            for v37 = 1:v18
                let v38 = v13[v37,v36]
                    if !isequal(v38,Inf)
                        for v39 = 1:v18
                            let v40 = v3[v39,v37]
                                if !isequal((v38 + v40),Inf)
                                    v14[v39,v36] <<min>>= (v38 + v40)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v41 = 1:v17
            for v42 = 1:v18
                v0[v42,v41] <<min>>= v14[v42,v41]
            end
        end
        v4[] += 1
        v15 .= 0
        for v43 = 1:v17
            for v44 = 1:v18
                let v45 = v0[v44,v43]
                    v15[] += Finch.and((v45 >= (v5[] + (v4[] * v6[]))),!isequal(v45,Inf))
                end
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v7,v8,v9,v10,v11,v3,v12,v4,v16,v6,v5,v0
    end
end)

function kernel_c87db9d2bfb54dceadbbe7d93391c519(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_c87db9d2bfb54dceadbbe7d93391c519_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 78
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1804 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1805 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#1787_nnz_count#1878 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#1786, #active#1787, #init_arg#1804, #init_arg#1805, D, G, ##active#1787_nnz_count#1878
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_824c96d2434f4bccaaf11439e3dddd23_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v3 .= Inf
        v7 .= 0
        v4 .= Inf
        for v18 = 1:v8
            for v19 = 1:v9
                let v20 = v0[v19,v18]
                    v3[v19,v18] <<Finch.initwrite(Inf)>>= v20
                    v7[] += !isequal(v20,Inf)
                    v4[v19,v18] <<Finch.initwrite(Inf)>>= v20
                end
            end
        end
        v5[] := finch_size(v1,0)
        v6[] := finch_size(v1,1)
        return v4,v3,v5,v6,v0,v2,v7
    end
end)

function kernel_824c96d2434f4bccaaf11439e3dddd23(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_824c96d2434f4bccaaf11439e3dddd23_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 79
# arguments: #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1801 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1875 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1876 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_new_new#1800, #D_prev#1786, #active#1787, #changed#1801, #init_arg#1875, #init_arg#1876, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_10da020780bf483aa713d1315dd13750_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := true
        v6[] := finch_size(v0,0)
        v7[] := finch_size(v0,1)
        return v1,v2,v0,v5,v6,v7,v3,v4
    end
end)

function kernel_10da020780bf483aa713d1315dd13750(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_10da020780bf483aa713d1315dd13750_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 80
# arguments: #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#1801 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_in_dense#1877 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1890 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1891 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#1787_alt#1874, ##active#1787_in_dense#1877, #D_new_new#1800, #D_prev#1786, #active#1787, #changed#1801, #init_arg#1890, #init_arg#1891, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_d9333655b9fc4ba6aef838f70805c4dc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := true
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v1,v7,v0,v2,v3,v4,v8,v9,v5,v6
    end
end)

function kernel_d9333655b9fc4ba6aef838f70805c4dc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_d9333655b9fc4ba6aef838f70805c4dc_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 81
# arguments: ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_in_dense#1877 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#1801 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_in_dense#1877, #D_new_new#1800, #D_prev#1786, #active#1787, #changed#1801, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_869f410dfb3f4490bb6c6d18dce78ec3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_869f410dfb3f4490bb6c6d18dce78ec3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_869f410dfb3f4490bb6c6d18dce78ec3_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 82
# arguments: ##active#1787_stored#1895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1787_stored#1896 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_est#1898 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1800_use_dense#1894 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_use_dense#1894, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_08f69842da5d4bfbbceb07bf6d53127d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min(((max(v0[],1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v12[] := (v11[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v12,v6,v4,v7,v3,v8,v9,v10,v2
    end
end)

function kernel_08f69842da5d4bfbbceb07bf6d53127d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_08f69842da5d4bfbbceb07bf6d53127d_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 83
# arguments: #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_nnz_count#1893 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#1800_alt#1889, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G, ##D_new_new#1800_nnz_count#1893
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_4451c230eb87499a8a4135e125ad602c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            v8[v27,v24] <<min>>= (v26 + v1[v27,v25])
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v28 = 1:v10
            for v29 = 1:v13
                v9[] += !isequal(v8[v29,v28],Inf)
            end
        end
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

function kernel_4451c230eb87499a8a4135e125ad602c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_4451c230eb87499a8a4135e125ad602c_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 84
# arguments: ##D_new_new#1800_stored#1899 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1800_stored#1900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_use_dense#1894 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1800_to_sparse#1901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_to_sparse#1901, ##D_new_new#1800_use_dense#1894, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_57bd966473a94491a0d1547a6cf1d939_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v3,v12,v11,v4,v2,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_57bd966473a94491a0d1547a6cf1d939(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_57bd966473a94491a0d1547a6cf1d939_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 85
# arguments: #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_use_dense#1894 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_use_dense#1894, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_d92556adf59a46bfbb6e109a848bdc09_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        v9[v25,v24] <<Finch.initwrite(Inf)>>= v26
                    end
                end
            end
        end
        return v9,v1,v2,v0,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_d92556adf59a46bfbb6e109a848bdc09(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_d92556adf59a46bfbb6e109a848bdc09_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 86
# arguments: #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_use_dense#1894 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_use_dense#1894, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_49957f599f964884b3b8689ac437eaa4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            let v28 = v1[v27,v25]
                                if !isequal((v26 + v28),Inf)
                                    v9[v27,v24] <<min>>= (v26 + v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v3,v4,v5,v6,v7,v0,v8,v1
    end
end)

function kernel_49957f599f964884b3b8689ac437eaa4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_49957f599f964884b3b8689ac437eaa4_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 87
# arguments: ##D_new_new#1800_use_dense#1894 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_14e195f8956b4b8a84dfe9f21218562a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_14e195f8956b4b8a84dfe9f21218562a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_14e195f8956b4b8a84dfe9f21218562a_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 88
# arguments: ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#1787_alt#1874_stored#1903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_est#1905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1800_use_dense#1902 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_use_dense#1902, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3558dfaaebed47c69fbd4de2da699f7e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min(((max(finch_size(v0,0),1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v11[] := (v10[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v11,v0,v4,v6,v7,v3,v8,v9,v2
    end
end)

function kernel_3558dfaaebed47c69fbd4de2da699f7e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_3558dfaaebed47c69fbd4de2da699f7e_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 89
# arguments: ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_nnz_count#1893 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#1800_alt#1889, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G, ##D_new_new#1800_nnz_count#1893
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_af9f8da4326749248d89669244b64710_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            v8[v27,v24] <<min>>= (v26 + v1[v27,v25])
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v28 = 1:v10
            for v29 = 1:v13
                v9[] += !isequal(v8[v29,v28],Inf)
            end
        end
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

function kernel_af9f8da4326749248d89669244b64710(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_af9f8da4326749248d89669244b64710_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 90
# arguments: ##D_new_new#1800_stored#1906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1800_stored#1907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_use_dense#1902 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1800_to_sparse#1908 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_to_sparse#1908, ##D_new_new#1800_use_dense#1902, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
# reuses kernel_57bd966473a94491a0d1547a6cf1d939

# block kernel 91
# arguments: #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_use_dense#1902 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_use_dense#1902, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
# reuses kernel_d92556adf59a46bfbb6e109a848bdc09

# block kernel 92
# arguments: ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_use_dense#1902 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_use_dense#1902, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_2a5f63e443d6492e94218ee8e4e6c4fe_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            let v28 = v1[v27,v25]
                                if !isequal((v26 + v28),Inf)
                                    v9[v27,v24] <<min>>= (v26 + v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v0,v3,v4,v5,v6,v7,v8,v1
    end
end)

function kernel_2a5f63e443d6492e94218ee8e4e6c4fe(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_2a5f63e443d6492e94218ee8e4e6c4fe_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 93
# arguments: ##D_new_new#1800_use_dense#1902 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
# reuses kernel_14e195f8956b4b8a84dfe9f21218562a

# block kernel 94
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_5b9aeaa5cef944c4a5a9df7bfe0a0045_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_5b9aeaa5cef944c4a5a9df7bfe0a0045(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_5b9aeaa5cef944c4a5a9df7bfe0a0045_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 95
# arguments: #D_stored#1880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#1881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1800_stored#1882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1800_stored#1883 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_est#1884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1787_use_dense#1879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_use_dense#1879, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0a74829202c94a63baf292c006c58f3b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(min((v0[] * v1[]),(v2[] * v3[])),(finch_size(v4,0) * finch_size(v4,1)))
        v15[] := (v14[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v6,v7,v15,v8,v9,v10,v11,v4,v12,v13
    end
end)

function kernel_0a74829202c94a63baf292c006c58f3b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_0a74829202c94a63baf292c006c58f3b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 96
# arguments: #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_nnz_count#1878 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G, ##active#1787_nnz_count#1878
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_7b3f8333ae83479e9d4c805dbef5dbed_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            v9[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            v10[] += !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v0,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_7b3f8333ae83479e9d4c805dbef5dbed(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_7b3f8333ae83479e9d4c805dbef5dbed_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 97
# arguments: ##active#1787_stored#1885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1787_stored#1886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_use_dense#1879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_to_sparse#1887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_to_sparse#1887, ##active#1787_use_dense#1879, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6c54edd8a2584cc8970e007b63050c6c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v3,v4,v5,v13,v12,v6,v7,v8,v9,v2,v10,v11
    end
end)

function kernel_6c54edd8a2584cc8970e007b63050c6c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_6c54edd8a2584cc8970e007b63050c6c_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 98
# arguments: #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_use_dense#1879 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_use_dense#1879, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_97054c0931d34ba48eb43de8cb8a578c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,Inf)
                        v10[v26,v25] <<Finch.initwrite(Inf)>>= v27
                    end
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v0,v8,v9
    end
end)

function kernel_97054c0931d34ba48eb43de8cb8a578c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_97054c0931d34ba48eb43de8cb8a578c_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 99
# arguments: #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_use_dense#1879 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_use_dense#1879, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_308d388becc040fd8f73fd896824addd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                                v10[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v10,v5,v0,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_308d388becc040fd8f73fd896824addd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_308d388becc040fd8f73fd896824addd_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 100
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_df6a7779e7864024806ebd8ab150545c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_df6a7779e7864024806ebd8ab150545c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_df6a7779e7864024806ebd8ab150545c_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 101
# arguments: #D_stored#1880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#1881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1800_stored#1882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1800_stored#1883 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_est#1884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1787_use_dense#1879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_use_dense#1879, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
# reuses kernel_0a74829202c94a63baf292c006c58f3b

# block kernel 102
# arguments: ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_nnz_count#1878 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G, ##active#1787_nnz_count#1878
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_899f47056f1d41728b71d9aabd9e71f5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            v9[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            v10[] += !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v3,v4,v5,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_899f47056f1d41728b71d9aabd9e71f5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_899f47056f1d41728b71d9aabd9e71f5_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 103
# arguments: ##active#1787_stored#1885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1787_stored#1886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_use_dense#1879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_to_sparse#1887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_to_sparse#1887, ##active#1787_use_dense#1879, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
# reuses kernel_6c54edd8a2584cc8970e007b63050c6c

# block kernel 104
# arguments: #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_use_dense#1879 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_use_dense#1879, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
# reuses kernel_97054c0931d34ba48eb43de8cb8a578c

# block kernel 105
# arguments: ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_use_dense#1879 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_use_dense#1879, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_8e908c2c01144819a00c3af3c6695151_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                                v10[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v3,v10,v4,v5,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_8e908c2c01144819a00c3af3c6695151(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_8e908c2c01144819a00c3af3c6695151_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 106
# arguments: ##active#1787_use_dense#1879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_in_dense#1877 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_in_dense#1877, ##active#1787_use_dense#1879, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3621d7efff74414f986b4cc1ec44514f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_3621d7efff74414f986b4cc1ec44514f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_3621d7efff74414f986b4cc1ec44514f_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 107
# arguments: #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_in_dense#1877 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_in_dense#1877, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, #changed#1801, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_36b9306073cf4d8aa419233be8b85c1e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,Inf)
                        v2[v27,v26] := v1[v27,v26]
                    end
                    v11[] |= !isequal(v28,Inf)
                end
            end
        end
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

function kernel_36b9306073cf4d8aa419233be8b85c1e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_36b9306073cf4d8aa419233be8b85c1e_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 108
# arguments: ##active#1787_alt#1874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_alt#1889 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1787_in_dense#1877 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1787 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_alt#1889, ##D_new_new#1800_in_dense#1892, ##active#1787_alt#1874, ##active#1787_in_dense#1877, #D_new_new#1800, #D_prev#1786, #G_stored#1897, #G_stored#1904, #active#1787, #changed#1801, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_531f0f87c0274c689fdaae7b1cb755d7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,Inf)
                        v2[v27,v26] := v1[v27,v26]
                    end
                    v11[] |= !isequal(v28,Inf)
                end
            end
        end
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

function kernel_531f0f87c0274c689fdaae7b1cb755d7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_531f0f87c0274c689fdaae7b1cb755d7_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 109
# arguments: ##active#1787_in_dense#1877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#1787_in_alt#1888 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_in_dense#1892, ##active#1787_in_alt#1888, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_251a44d4a6eb4874a14d6ee62c5fcdfe_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_251a44d4a6eb4874a14d6ee62c5fcdfe(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_251a44d4a6eb4874a14d6ee62c5fcdfe_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 110
# arguments: ##D_new_new#1800_in_dense#1892 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1800_in_alt#1909 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1800_in_alt#1909, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f7279b34a38d40aaaf8bef77cd9ba82a_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_f7279b34a38d40aaaf8bef77cd9ba82a(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_f7279b34a38d40aaaf8bef77cd9ba82a_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local _init_arg_1744, _init_arg_1745, D_new, D, _ok_1778, _condition_1779, _delta_1746, _start_1747, _init_arg_1749, _init_arg_1750, _D_bucket_1748, _ok_1757, _condition_1777, _init_arg_1763, _init_arg_1764, _D_reached_1762, _bucket_1758, _remaining_1759, _condition_1765, _init_arg_1790, _init_arg_1791, _active_1781, __active_1781_nnz_count_1810, _init_arg_1792, _init_arg_1793, __D_reached_1762_new_1788, ___D_reached_1762_new_1788_nnz_count_1823, _init_arg_1807, _init_arg_1808, __active_1781_alt_1806, _init_arg_1820, _init_arg_1821, ___D_reached_1762_new_1788_alt_1819, _G_stored_1827, _G_stored_1834, _lo_1760, _hi_1761, __D_bucket_1748_prev_1780, _changed_1789, __active_1781_in_dense_1809, ___D_reached_1762_new_1788_in_dense_1822, __active_1781_stored_1825, __active_1781_stored_1826, ___D_reached_1762_new_1788_est_1828, ___D_reached_1762_new_1788_use_dense_1824, ___D_reached_1762_new_1788_stored_1829, ___D_reached_1762_new_1788_stored_1830, ___D_reached_1762_new_1788_to_sparse_1831, ___active_1781_alt_1806_stored_1833, ___D_reached_1762_new_1788_est_1835, ___D_reached_1762_new_1788_use_dense_1832, ___D_reached_1762_new_1788_stored_1836, ___D_reached_1762_new_1788_stored_1837, ___D_reached_1762_new_1788_to_sparse_1838, ___D_reached_1762_new_1788_stored_1812, ___D_reached_1762_new_1788_stored_1813, __active_1781_est_1814, __active_1781_use_dense_1811, __active_1781_stored_1815, __active_1781_stored_1816, __active_1781_to_sparse_1817, __active_1781_in_alt_1818, ___D_reached_1762_new_1788_in_alt_1839, _G_L_1751, _G_H_1754, _init_arg_1771, _init_arg_1772, _D_reached_1770, _bucket_1766, _remaining_1767, _condition_1776, _init_arg_1796, _init_arg_1797, _active_1783, __active_1783_nnz_count_1844, _init_arg_1798, _init_arg_1799, __D_reached_1770_new_1794, ___D_reached_1770_new_1794_nnz_count_1857, _init_arg_1841, _init_arg_1842, __active_1783_alt_1840, _init_arg_1854, _init_arg_1855, ___D_reached_1770_new_1794_alt_1853, __G_L_1751_stored_1861, __G_L_1751_stored_1868, _lo_1768, _hi_1769, __D_bucket_1748_prev_1782, _changed_1795, __active_1783_in_dense_1843, ___D_reached_1770_new_1794_in_dense_1856, __active_1783_stored_1859, __active_1783_stored_1860, ___D_reached_1770_new_1794_est_1862, ___D_reached_1770_new_1794_use_dense_1858, ___D_reached_1770_new_1794_stored_1863, ___D_reached_1770_new_1794_stored_1864, ___D_reached_1770_new_1794_to_sparse_1865, ___active_1783_alt_1840_stored_1867, ___D_reached_1770_new_1794_est_1869, ___D_reached_1770_new_1794_use_dense_1866, ___D_reached_1770_new_1794_stored_1870, ___D_reached_1770_new_1794_stored_1871, ___D_reached_1770_new_1794_to_sparse_1872, ___D_reached_1770_new_1794_stored_1846, ___D_reached_1770_new_1794_stored_1847, __active_1783_est_1848, __active_1783_use_dense_1845, __active_1783_stored_1849, __active_1783_stored_1850, __active_1783_to_sparse_1851, __active_1783_in_alt_1852, ___D_reached_1770_new_1794_in_alt_1873, _D_reached_heavy_1773, _active_1787, _D_prev_1786, _init_arg_1804, _init_arg_1805, __active_1787_nnz_count_1878, _D_new_new_1800, __D_new_new_1800_nnz_count_1893, _changed_1801, _init_arg_1875, _init_arg_1876, __active_1787_alt_1874, __active_1787_in_dense_1877, _init_arg_1890, _init_arg_1891, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, _G_stored_1897, _G_stored_1904, __active_1787_stored_1895, __active_1787_stored_1896, __D_new_new_1800_est_1898, __D_new_new_1800_use_dense_1894, __D_new_new_1800_stored_1899, __D_new_new_1800_stored_1900, __D_new_new_1800_to_sparse_1901, ___active_1787_alt_1874_stored_1903, __D_new_new_1800_est_1905, __D_new_new_1800_use_dense_1902, __D_new_new_1800_stored_1906, __D_new_new_1800_stored_1907, __D_new_new_1800_to_sparse_1908, _D_stored_1880, _D_stored_1881, __D_new_new_1800_stored_1882, __D_new_new_1800_stored_1883, __active_1787_est_1884, __active_1787_use_dense_1879, __active_1787_stored_1885, __active_1787_stored_1886, __active_1787_to_sparse_1887, __active_1787_in_alt_1888, __D_new_new_1800_in_alt_1909
    glam_args = (G, S, )
    _init_arg_1744 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_1745 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1744, _init_arg_1745, G, S, ) = kernel_b734cb21634d443498f7304503808e98(S, G, _init_arg_1744, _init_arg_1745)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1744[]) * Int(_init_arg_1745[]))), Int(_init_arg_1745[])), Int(_init_arg_1744[])))
    _init_arg_1744 = glam_release!(_init_arg_1744, glam_args)
    _init_arg_1745 = glam_release!(_init_arg_1745, glam_args)
    D = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_1778 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _condition_1779 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_1779, D, D_new, G, ) = kernel_b7fa3d0dbcfc459bbc603eaf33f8e084(S, G, D_new, D, _ok_1778, _condition_1779, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_1778 = glam_release!(_ok_1778, glam_args)
    if _condition_1779[]
        _condition_1779 = glam_release!(_condition_1779, glam_args)
        _delta_1746 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _start_1747 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_1749 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_1750 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_1746, _init_arg_1749, _init_arg_1750, _start_1747, D, G, ) = kernel_a231dbe7a3e24c058b8e1aa9eb880506(D, G, _delta_1746, _start_1747, _init_arg_1749, _init_arg_1750, finch_size(D, 0), finch_size(D, 1))
        D_new = glam_release!(D_new, glam_args)
        _D_bucket_1748 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1749[]) * Int(_init_arg_1750[]))), Int(_init_arg_1750[])), Int(_init_arg_1749[])))
        _init_arg_1749 = glam_release!(_init_arg_1749, glam_args)
        _init_arg_1750 = glam_release!(_init_arg_1750, glam_args)
        _ok_1757 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _condition_1777 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_D_bucket_1748, _condition_1777, _delta_1746, _start_1747, D, G, ) = kernel_3b4750f9450d45ae8b06b027526cf905(G, _delta_1746, _D_bucket_1748, _start_1747, D, _ok_1757, _condition_1777, finch_size(G, 0), finch_size(G, 1))
        _ok_1757 = glam_release!(_ok_1757, glam_args)
        if _condition_1777[]
            _condition_1777 = glam_release!(_condition_1777, glam_args)
            _init_arg_1763 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_1764 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_bucket_1748, _delta_1746, _init_arg_1763, _init_arg_1764, _start_1747, D, G, ) = kernel_ee1d827a41754be693455ff729d3ef98(D, _D_bucket_1748, _delta_1746, _start_1747, G, _init_arg_1763, _init_arg_1764)
            _D_reached_1762 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1763[]) * Int(_init_arg_1764[]))), Int(_init_arg_1764[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_1763[]) + 1)), zeros(Bool, Int(_init_arg_1763[]) * Int(_init_arg_1764[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_1763[])))
            _init_arg_1763 = glam_release!(_init_arg_1763, glam_args)
            _init_arg_1764 = glam_release!(_init_arg_1764, glam_args)
            _bucket_1758 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_1759 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_1765 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _init_arg_1790 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_1791 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_reached_1762, _bucket_1758, _condition_1765, _delta_1746, _init_arg_1790, _init_arg_1791, _start_1747, D, G, ) = kernel_0d46a426e160429387df8534cda2fabb(_D_bucket_1748, _D_reached_1762, _delta_1746, _start_1747, D, G, _bucket_1758, _remaining_1759, _condition_1765, _init_arg_1790, _init_arg_1791)
            _D_bucket_1748 = glam_release!(_D_bucket_1748, glam_args)
            _remaining_1759 = glam_release!(_remaining_1759, glam_args)
            _active_1781 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1790[]) * Int(_init_arg_1791[]))), Int(_init_arg_1791[])), Int(_init_arg_1790[])))
            _init_arg_1790 = glam_release!(_init_arg_1790, glam_args)
            _init_arg_1791 = glam_release!(_init_arg_1791, glam_args)
            __active_1781_nnz_count_1810 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_1781_nnz_count_1810 = glam_release!(__active_1781_nnz_count_1810, glam_args)
            _init_arg_1792 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_1793 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_active_1781, _bucket_1758, _condition_1765, _delta_1746, _init_arg_1792, _init_arg_1793, _start_1747, D, G, ) = kernel_0d1e72a314234dfea86786cba8a7df03(_D_reached_1762, _active_1781, _bucket_1758, _condition_1765, _delta_1746, _start_1747, D, G, _init_arg_1792, _init_arg_1793)
            _D_reached_1762 = glam_release!(_D_reached_1762, glam_args)
            __D_reached_1762_new_1788 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1792[]) * Int(_init_arg_1793[]))), Int(_init_arg_1793[])), Int(_init_arg_1792[])))
            _init_arg_1792 = glam_release!(_init_arg_1792, glam_args)
            _init_arg_1793 = glam_release!(_init_arg_1793, glam_args)
            ___D_reached_1762_new_1788_nnz_count_1823 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_1807 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_1808 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_1762_new_1788, _bucket_1758, _condition_1765, _delta_1746, _init_arg_1807, _init_arg_1808, _start_1747, D, G, ) = kernel_b155ca750347482c8ebce7661b341d33(_active_1781, __D_reached_1762_new_1788, _bucket_1758, _condition_1765, _delta_1746, _start_1747, D, G, _init_arg_1807, _init_arg_1808)
            _active_1781 = glam_release!(_active_1781, glam_args)
            __active_1781_alt_1806 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1807[]) * Int(_init_arg_1808[]))), Int(_init_arg_1808[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_1807[]) + 1)), zeros(Bool, Int(_init_arg_1807[]) * Int(_init_arg_1808[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_1807[])))
            _init_arg_1807 = glam_release!(_init_arg_1807, glam_args)
            _init_arg_1808 = glam_release!(_init_arg_1808, glam_args)
            _init_arg_1820 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_1821 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_1762_new_1788, __active_1781_alt_1806, _bucket_1758, _condition_1765, _delta_1746, _init_arg_1820, _init_arg_1821, _start_1747, D, G, ) = kernel_3904a9fca94d488bab5255e443ba5a53(__D_reached_1762_new_1788, __active_1781_alt_1806, _bucket_1758, _condition_1765, _delta_1746, _start_1747, D, G, _init_arg_1820, _init_arg_1821)
            ___D_reached_1762_new_1788_alt_1819 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1820[]) * Int(_init_arg_1821[]))), Int(_init_arg_1821[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_1820[]) + 1)), zeros(Bool, Int(_init_arg_1820[]) * Int(_init_arg_1821[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_1820[])))
            _init_arg_1820 = glam_release!(_init_arg_1820, glam_args)
            _init_arg_1821 = glam_release!(_init_arg_1821, glam_args)
            _G_stored_1827 = glam_dimension_size(G, 1)
            _G_stored_1834 = glam_dimension_size(G, 1)
            while _condition_1765[]
                _condition_1765 = glam_release!(_condition_1765, glam_args)
                _lo_1760 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _hi_1761 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _active_1781 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_1748_prev_1780 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_1789 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_1781_in_dense_1809 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                ___D_reached_1762_new_1788_in_dense_1822 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_1781_nnz_count_1810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_in_dense_1809, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _changed_1789, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, __active_1781_nnz_count_1810, ) = kernel_eed6505168ab441eb05c7893e3a75673(_start_1747, _bucket_1758, _delta_1746, D, ___D_reached_1762_new_1788_alt_1819, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, G, _lo_1760, _hi_1761, _active_1781, __D_bucket_1748_prev_1780, _changed_1789, __active_1781_in_dense_1809, ___D_reached_1762_new_1788_in_dense_1822, __active_1781_nnz_count_1810, finch_size(D, 0), finch_size(D, 1))
                while _changed_1789[]
                    _changed_1789 = glam_release!(_changed_1789, glam_args)
                    ___D_reached_1762_new_1788_in_dense_1822 = glam_release!(___D_reached_1762_new_1788_in_dense_1822, glam_args)
                    if __active_1781_in_dense_1809[]
                        __active_1781_in_dense_1809 = glam_release!(__active_1781_in_dense_1809, glam_args)
                        __active_1781_stored_1825 = glam_nnz(_active_1781, __active_1781_nnz_count_1810, 0)
                        __active_1781_stored_1826 = glam_nnz(_active_1781, __active_1781_nnz_count_1810, 1)
                        ___D_reached_1762_new_1788_est_1828 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_1762_new_1788_use_dense_1824 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_use_dense_1824, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_b4d5189de338430faca3365a043f78af(__active_1781_stored_1825, __active_1781_stored_1826, G, _G_stored_1827, __D_reached_1762_new_1788, ___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, __active_1781_alt_1806, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, ___D_reached_1762_new_1788_est_1828, ___D_reached_1762_new_1788_use_dense_1824)
                        ___D_reached_1762_new_1788_est_1828 = glam_release!(___D_reached_1762_new_1788_est_1828, glam_args)
                        __active_1781_stored_1825 = glam_release!(__active_1781_stored_1825, glam_args)
                        __active_1781_stored_1826 = glam_release!(__active_1781_stored_1826, glam_args)
                        if ___D_reached_1762_new_1788_use_dense_1824[]
                            ___D_reached_1762_new_1788_nnz_count_1823 = glam_release!(___D_reached_1762_new_1788_nnz_count_1823, glam_args)
                            __D_reached_1762_new_1788 = glam_release!(__D_reached_1762_new_1788, glam_args)
                            __D_reached_1762_new_1788 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_1781, 0), finch_size(G, 1), ))
                            ___D_reached_1762_new_1788_nnz_count_1823 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ___D_reached_1762_new_1788_nnz_count_1823, ) = kernel_0d7ca86dc6344ad6a95b03f1db092a17(_active_1781, G, ___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, __D_reached_1762_new_1788, ___D_reached_1762_new_1788_nnz_count_1823, finch_size(_active_1781, 0), finch_size(_active_1781, 1), finch_size(G, 1))
                            ___D_reached_1762_new_1788_use_dense_1824 = glam_release!(___D_reached_1762_new_1788_use_dense_1824, glam_args)
                            ___D_reached_1762_new_1788_stored_1829 = glam_nnz(__D_reached_1762_new_1788, ___D_reached_1762_new_1788_nnz_count_1823, 0)
                            ___D_reached_1762_new_1788_stored_1830 = glam_nnz(__D_reached_1762_new_1788, ___D_reached_1762_new_1788_nnz_count_1823, 1)
                            ___D_reached_1762_new_1788_use_dense_1824 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_1762_new_1788_to_sparse_1831 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_to_sparse_1831, ___D_reached_1762_new_1788_use_dense_1824, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_f6923f2be1634b058808d47b48678dc4(___D_reached_1762_new_1788_stored_1829, ___D_reached_1762_new_1788_stored_1830, __D_reached_1762_new_1788, ___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ___D_reached_1762_new_1788_use_dense_1824, ___D_reached_1762_new_1788_to_sparse_1831)
                            ___D_reached_1762_new_1788_stored_1829 = glam_release!(___D_reached_1762_new_1788_stored_1829, glam_args)
                            ___D_reached_1762_new_1788_stored_1830 = glam_release!(___D_reached_1762_new_1788_stored_1830, glam_args)
                            if ___D_reached_1762_new_1788_to_sparse_1831[]
                                ___D_reached_1762_new_1788_to_sparse_1831 = glam_release!(___D_reached_1762_new_1788_to_sparse_1831, glam_args)
                                ___D_reached_1762_new_1788_alt_1819 = glam_release!(___D_reached_1762_new_1788_alt_1819, glam_args)
                                ___D_reached_1762_new_1788_alt_1819 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1762_new_1788, 0), finch_size(__D_reached_1762_new_1788, 1), ))
                                (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_use_dense_1824, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_b6e5da2df8f2426fa0a428213ecb199f(__D_reached_1762_new_1788, ___D_reached_1762_new_1788_use_dense_1824, __D_bucket_1748_prev_1780, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ___D_reached_1762_new_1788_alt_1819, finch_size(__D_reached_1762_new_1788, 0), finch_size(__D_reached_1762_new_1788, 1))
                            else
                                ___D_reached_1762_new_1788_to_sparse_1831 = glam_release!(___D_reached_1762_new_1788_to_sparse_1831, glam_args)
                            end
                        else
                            ___D_reached_1762_new_1788_alt_1819 = glam_release!(___D_reached_1762_new_1788_alt_1819, glam_args)
                            ___D_reached_1762_new_1788_alt_1819 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1781, 0), finch_size(G, 1), ))
                            (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_use_dense_1824, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_dc0d4a39f5c749ecac61eb2214eb0f32(_active_1781, G, ___D_reached_1762_new_1788_use_dense_1824, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, ___D_reached_1762_new_1788_alt_1819, finch_size(_active_1781, 0), finch_size(_active_1781, 1), finch_size(G, 1))
                        end
                        ___D_reached_1762_new_1788_in_dense_1822 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_3ce5c26cf16343d0ad5b2635c082226d(___D_reached_1762_new_1788_use_dense_1824, ___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ___D_reached_1762_new_1788_in_dense_1822)
                        ___D_reached_1762_new_1788_use_dense_1824 = glam_release!(___D_reached_1762_new_1788_use_dense_1824, glam_args)
                    else
                        __active_1781_in_dense_1809 = glam_release!(__active_1781_in_dense_1809, glam_args)
                        ___active_1781_alt_1806_stored_1833 = glam_dimension_size(__active_1781_alt_1806, 1)
                        ___D_reached_1762_new_1788_est_1835 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_1762_new_1788_use_dense_1832 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_use_dense_1832, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_6a6325517e434c7f81ea2ef3a775cb67(__active_1781_alt_1806, ___active_1781_alt_1806_stored_1833, G, _G_stored_1834, __D_reached_1762_new_1788, ___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, _G_stored_1827, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, ___D_reached_1762_new_1788_est_1835, ___D_reached_1762_new_1788_use_dense_1832)
                        ___D_reached_1762_new_1788_est_1835 = glam_release!(___D_reached_1762_new_1788_est_1835, glam_args)
                        ___active_1781_alt_1806_stored_1833 = glam_release!(___active_1781_alt_1806_stored_1833, glam_args)
                        if ___D_reached_1762_new_1788_use_dense_1832[]
                            ___D_reached_1762_new_1788_nnz_count_1823 = glam_release!(___D_reached_1762_new_1788_nnz_count_1823, glam_args)
                            __D_reached_1762_new_1788 = glam_release!(__D_reached_1762_new_1788, glam_args)
                            __D_reached_1762_new_1788 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_1781_alt_1806, 0), finch_size(G, 1), ))
                            ___D_reached_1762_new_1788_nnz_count_1823 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ___D_reached_1762_new_1788_nnz_count_1823, ) = kernel_d503334145624f3d894bd07971435dd4(__active_1781_alt_1806, G, ___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, __D_reached_1762_new_1788, ___D_reached_1762_new_1788_nnz_count_1823, finch_size(__active_1781_alt_1806, 0), finch_size(__active_1781_alt_1806, 1), finch_size(G, 1))
                            ___D_reached_1762_new_1788_use_dense_1832 = glam_release!(___D_reached_1762_new_1788_use_dense_1832, glam_args)
                            ___D_reached_1762_new_1788_stored_1836 = glam_nnz(__D_reached_1762_new_1788, ___D_reached_1762_new_1788_nnz_count_1823, 0)
                            ___D_reached_1762_new_1788_stored_1837 = glam_nnz(__D_reached_1762_new_1788, ___D_reached_1762_new_1788_nnz_count_1823, 1)
                            ___D_reached_1762_new_1788_use_dense_1832 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_1762_new_1788_to_sparse_1838 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_to_sparse_1838, ___D_reached_1762_new_1788_use_dense_1832, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_f6923f2be1634b058808d47b48678dc4(___D_reached_1762_new_1788_stored_1836, ___D_reached_1762_new_1788_stored_1837, __D_reached_1762_new_1788, ___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ___D_reached_1762_new_1788_use_dense_1832, ___D_reached_1762_new_1788_to_sparse_1838)
                            ___D_reached_1762_new_1788_stored_1836 = glam_release!(___D_reached_1762_new_1788_stored_1836, glam_args)
                            ___D_reached_1762_new_1788_stored_1837 = glam_release!(___D_reached_1762_new_1788_stored_1837, glam_args)
                            if ___D_reached_1762_new_1788_to_sparse_1838[]
                                ___D_reached_1762_new_1788_to_sparse_1838 = glam_release!(___D_reached_1762_new_1788_to_sparse_1838, glam_args)
                                ___D_reached_1762_new_1788_alt_1819 = glam_release!(___D_reached_1762_new_1788_alt_1819, glam_args)
                                ___D_reached_1762_new_1788_alt_1819 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1762_new_1788, 0), finch_size(__D_reached_1762_new_1788, 1), ))
                                (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_use_dense_1832, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_b6e5da2df8f2426fa0a428213ecb199f(__D_reached_1762_new_1788, ___D_reached_1762_new_1788_use_dense_1832, __D_bucket_1748_prev_1780, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ___D_reached_1762_new_1788_alt_1819, finch_size(__D_reached_1762_new_1788, 0), finch_size(__D_reached_1762_new_1788, 1))
                            else
                                ___D_reached_1762_new_1788_to_sparse_1838 = glam_release!(___D_reached_1762_new_1788_to_sparse_1838, glam_args)
                            end
                        else
                            ___D_reached_1762_new_1788_alt_1819 = glam_release!(___D_reached_1762_new_1788_alt_1819, glam_args)
                            ___D_reached_1762_new_1788_alt_1819 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_1781_alt_1806, 0), finch_size(G, 1), ))
                            (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_use_dense_1832, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_dd09ca70b4ba4f70bea1bf141a82c7fe(__active_1781_alt_1806, G, ___D_reached_1762_new_1788_use_dense_1832, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, ___D_reached_1762_new_1788_alt_1819, finch_size(__active_1781_alt_1806, 0), finch_size(__active_1781_alt_1806, 1), finch_size(G, 1))
                        end
                        ___D_reached_1762_new_1788_in_dense_1822 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_3ce5c26cf16343d0ad5b2635c082226d(___D_reached_1762_new_1788_use_dense_1832, ___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ___D_reached_1762_new_1788_in_dense_1822)
                        ___D_reached_1762_new_1788_use_dense_1832 = glam_release!(___D_reached_1762_new_1788_use_dense_1832, glam_args)
                    end
                    if ___D_reached_1762_new_1788_in_dense_1822[]
                        (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_f6061959c4494e11b06367aaf1fb49c1(D, __D_reached_1762_new_1788, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, G, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_1762_new_1788_stored_1812 = glam_nnz(__D_reached_1762_new_1788, ___D_reached_1762_new_1788_nnz_count_1823, 0)
                        ___D_reached_1762_new_1788_stored_1813 = glam_nnz(__D_reached_1762_new_1788, ___D_reached_1762_new_1788_nnz_count_1823, 1)
                        __active_1781_est_1814 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_1781_use_dense_1811 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_20503721c8ca4938a75393d9201524cb(___D_reached_1762_new_1788_stored_1812, ___D_reached_1762_new_1788_stored_1813, _active_1781, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, __active_1781_est_1814, __active_1781_use_dense_1811)
                        ___D_reached_1762_new_1788_stored_1812 = glam_release!(___D_reached_1762_new_1788_stored_1812, glam_args)
                        ___D_reached_1762_new_1788_stored_1813 = glam_release!(___D_reached_1762_new_1788_stored_1813, glam_args)
                        __active_1781_est_1814 = glam_release!(__active_1781_est_1814, glam_args)
                        if __active_1781_use_dense_1811[]
                            __active_1781_nnz_count_1810 = glam_release!(__active_1781_nnz_count_1810, glam_args)
                            _active_1781 = glam_release!(_active_1781, glam_args)
                            _active_1781 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_reached_1762_new_1788, 0), finch_size(__D_reached_1762_new_1788, 1), ))
                            __active_1781_nnz_count_1810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, __active_1781_nnz_count_1810, ) = kernel_5a3bfa75daa1489997362d3d9b9a656f(__D_reached_1762_new_1788, __D_bucket_1748_prev_1780, D, _lo_1760, _hi_1761, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _start_1747, G, _active_1781, __active_1781_nnz_count_1810, finch_size(__D_reached_1762_new_1788, 0), finch_size(__D_reached_1762_new_1788, 1))
                            __active_1781_use_dense_1811 = glam_release!(__active_1781_use_dense_1811, glam_args)
                            __active_1781_stored_1815 = glam_nnz(_active_1781, __active_1781_nnz_count_1810, 0)
                            __active_1781_stored_1816 = glam_nnz(_active_1781, __active_1781_nnz_count_1810, 1)
                            __active_1781_use_dense_1811 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_1781_to_sparse_1817 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_to_sparse_1817, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_e2ae41a3b33141d4ae7232992a7dc9bd(__active_1781_stored_1815, __active_1781_stored_1816, _active_1781, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, __active_1781_use_dense_1811, __active_1781_to_sparse_1817)
                            __active_1781_stored_1815 = glam_release!(__active_1781_stored_1815, glam_args)
                            __active_1781_stored_1816 = glam_release!(__active_1781_stored_1816, glam_args)
                            if __active_1781_to_sparse_1817[]
                                __active_1781_to_sparse_1817 = glam_release!(__active_1781_to_sparse_1817, glam_args)
                                __active_1781_alt_1806 = glam_release!(__active_1781_alt_1806, glam_args)
                                __active_1781_alt_1806 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1781, 0), finch_size(_active_1781, 1), ))
                                (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_64bed1126fed4e80bf40e81aeeb4916b(_active_1781, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, __active_1781_alt_1806, finch_size(_active_1781, 0), finch_size(_active_1781, 1))
                            else
                                __active_1781_to_sparse_1817 = glam_release!(__active_1781_to_sparse_1817, glam_args)
                            end
                        else
                            __active_1781_alt_1806 = glam_release!(__active_1781_alt_1806, glam_args)
                            __active_1781_alt_1806 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1762_new_1788, 0), finch_size(__D_reached_1762_new_1788, 1), ))
                            (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_e46b46bbaab448958e1825737d5346eb(__D_reached_1762_new_1788, __D_bucket_1748_prev_1780, D, _lo_1760, _hi_1761, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _start_1747, G, __active_1781_alt_1806, finch_size(__D_reached_1762_new_1788, 0), finch_size(__D_reached_1762_new_1788, 1))
                        end
                    else
                        (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_bbe38479558e471e9954ac89a18472b4(D, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, G, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_1762_new_1788_stored_1812 = glam_dimension_size(___D_reached_1762_new_1788_alt_1819, 0)
                        ___D_reached_1762_new_1788_stored_1813 = glam_dimension_size(___D_reached_1762_new_1788_alt_1819, 1)
                        __active_1781_est_1814 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_1781_use_dense_1811 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_20503721c8ca4938a75393d9201524cb(___D_reached_1762_new_1788_stored_1812, ___D_reached_1762_new_1788_stored_1813, _active_1781, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, __active_1781_est_1814, __active_1781_use_dense_1811)
                        ___D_reached_1762_new_1788_stored_1812 = glam_release!(___D_reached_1762_new_1788_stored_1812, glam_args)
                        ___D_reached_1762_new_1788_stored_1813 = glam_release!(___D_reached_1762_new_1788_stored_1813, glam_args)
                        __active_1781_est_1814 = glam_release!(__active_1781_est_1814, glam_args)
                        if __active_1781_use_dense_1811[]
                            __active_1781_nnz_count_1810 = glam_release!(__active_1781_nnz_count_1810, glam_args)
                            _active_1781 = glam_release!(_active_1781, glam_args)
                            _active_1781 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_1762_new_1788_alt_1819, 0), finch_size(___D_reached_1762_new_1788_alt_1819, 1), ))
                            __active_1781_nnz_count_1810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, __active_1781_nnz_count_1810, ) = kernel_ce15b78d157f466ab7913c79ceec5f3b(___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, D, _lo_1760, _hi_1761, ___D_reached_1762_new_1788_in_dense_1822, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _start_1747, G, _active_1781, __active_1781_nnz_count_1810, finch_size(___D_reached_1762_new_1788_alt_1819, 0), finch_size(___D_reached_1762_new_1788_alt_1819, 1))
                            __active_1781_use_dense_1811 = glam_release!(__active_1781_use_dense_1811, glam_args)
                            __active_1781_stored_1815 = glam_nnz(_active_1781, __active_1781_nnz_count_1810, 0)
                            __active_1781_stored_1816 = glam_nnz(_active_1781, __active_1781_nnz_count_1810, 1)
                            __active_1781_use_dense_1811 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_1781_to_sparse_1817 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_to_sparse_1817, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_e2ae41a3b33141d4ae7232992a7dc9bd(__active_1781_stored_1815, __active_1781_stored_1816, _active_1781, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, __active_1781_use_dense_1811, __active_1781_to_sparse_1817)
                            __active_1781_stored_1815 = glam_release!(__active_1781_stored_1815, glam_args)
                            __active_1781_stored_1816 = glam_release!(__active_1781_stored_1816, glam_args)
                            if __active_1781_to_sparse_1817[]
                                __active_1781_to_sparse_1817 = glam_release!(__active_1781_to_sparse_1817, glam_args)
                                __active_1781_alt_1806 = glam_release!(__active_1781_alt_1806, glam_args)
                                __active_1781_alt_1806 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1781, 0), finch_size(_active_1781, 1), ))
                                (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_64bed1126fed4e80bf40e81aeeb4916b(_active_1781, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, __active_1781_alt_1806, finch_size(_active_1781, 0), finch_size(_active_1781, 1))
                            else
                                __active_1781_to_sparse_1817 = glam_release!(__active_1781_to_sparse_1817, glam_args)
                            end
                        else
                            __active_1781_alt_1806 = glam_release!(__active_1781_alt_1806, glam_args)
                            __active_1781_alt_1806 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_1762_new_1788_alt_1819, 0), finch_size(___D_reached_1762_new_1788_alt_1819, 1), ))
                            (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_b4ae46b305b1463f81ba76cad6bb1e77(___D_reached_1762_new_1788_alt_1819, __D_bucket_1748_prev_1780, D, _lo_1760, _hi_1761, ___D_reached_1762_new_1788_in_dense_1822, __D_reached_1762_new_1788, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _start_1747, G, __active_1781_alt_1806, finch_size(___D_reached_1762_new_1788_alt_1819, 0), finch_size(___D_reached_1762_new_1788_alt_1819, 1))
                        end
                    end
                    __active_1781_in_dense_1809 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_in_dense_1809, __active_1781_use_dense_1811, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_866c336508954ebc90c0f2f38910cfe6(__active_1781_use_dense_1811, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, __active_1781_in_dense_1809)
                    if __active_1781_use_dense_1811[]
                        __active_1781_use_dense_1811 = glam_release!(__active_1781_use_dense_1811, glam_args)
                        _changed_1789 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_in_dense_1809, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _changed_1789, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_406bbc79979e4e018e361d6a9f1dc78e(_active_1781, D, _lo_1760, _hi_1761, __D_bucket_1748_prev_1780, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_in_dense_1809, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _start_1747, G, _changed_1789, finch_size(_active_1781, 0), finch_size(_active_1781, 1))
                    else
                        __active_1781_use_dense_1811 = glam_release!(__active_1781_use_dense_1811, glam_args)
                        _changed_1789 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_bucket_1748_prev_1780, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_in_dense_1809, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _changed_1789, _delta_1746, _hi_1761, _lo_1760, _start_1747, D, G, ) = kernel_7b774310ab2b48bca7103211eaf6f5d9(__active_1781_alt_1806, D, _lo_1760, _hi_1761, __D_bucket_1748_prev_1780, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_reached_1762_new_1788, __active_1781_in_dense_1809, _G_stored_1827, _G_stored_1834, _active_1781, _bucket_1758, _delta_1746, _start_1747, G, _changed_1789, finch_size(__active_1781_alt_1806, 0), finch_size(__active_1781_alt_1806, 1))
                    end
                end
                _changed_1789 = glam_release!(_changed_1789, glam_args)
                __active_1781_in_alt_1818 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_reached_1762_new_1788, __active_1781_alt_1806, __active_1781_in_alt_1818, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _start_1747, D, G, ) = kernel_a8b29e43503942a58b6d91dca0ab5fe5(__active_1781_in_dense_1809, ___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_dense_1822, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _start_1747, D, G, __active_1781_in_alt_1818)
                __D_bucket_1748_prev_1780 = glam_release!(__D_bucket_1748_prev_1780, glam_args)
                __active_1781_in_dense_1809 = glam_release!(__active_1781_in_dense_1809, glam_args)
                __active_1781_nnz_count_1810 = glam_release!(__active_1781_nnz_count_1810, glam_args)
                _active_1781 = glam_release!(_active_1781, glam_args)
                _hi_1761 = glam_release!(_hi_1761, glam_args)
                _lo_1760 = glam_release!(_lo_1760, glam_args)
                if __active_1781_in_alt_1818[]
                    __active_1781_in_alt_1818 = glam_release!(__active_1781_in_alt_1818, glam_args)
                else
                    __active_1781_in_alt_1818 = glam_release!(__active_1781_in_alt_1818, glam_args)
                end
                ___D_reached_1762_new_1788_in_alt_1839 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_1762_new_1788_alt_1819, ___D_reached_1762_new_1788_in_alt_1839, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _start_1747, D, G, ) = kernel_3aadba32b3b943e3ab9b395a1dd55c08(___D_reached_1762_new_1788_in_dense_1822, ___D_reached_1762_new_1788_alt_1819, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _start_1747, D, G, ___D_reached_1762_new_1788_in_alt_1839)
                ___D_reached_1762_new_1788_in_dense_1822 = glam_release!(___D_reached_1762_new_1788_in_dense_1822, glam_args)
                if ___D_reached_1762_new_1788_in_alt_1839[]
                    ___D_reached_1762_new_1788_in_alt_1839 = glam_release!(___D_reached_1762_new_1788_in_alt_1839, glam_args)
                    ___D_reached_1762_new_1788_nnz_count_1823 = glam_release!(___D_reached_1762_new_1788_nnz_count_1823, glam_args)
                    __D_reached_1762_new_1788 = glam_release!(__D_reached_1762_new_1788, glam_args)
                    __D_reached_1762_new_1788 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_1762_new_1788_alt_1819, 0), finch_size(___D_reached_1762_new_1788_alt_1819, 1), ))
                    ___D_reached_1762_new_1788_nnz_count_1823 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (___D_reached_1762_new_1788_alt_1819, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _start_1747, D, G, ___D_reached_1762_new_1788_nnz_count_1823, ) = kernel_837e895d31ce432daa5f5c31b7445cbc(___D_reached_1762_new_1788_alt_1819, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _delta_1746, _start_1747, D, G, __D_reached_1762_new_1788, ___D_reached_1762_new_1788_nnz_count_1823, finch_size(___D_reached_1762_new_1788_alt_1819, 0), finch_size(___D_reached_1762_new_1788_alt_1819, 1))
                else
                    ___D_reached_1762_new_1788_in_alt_1839 = glam_release!(___D_reached_1762_new_1788_in_alt_1839, glam_args)
                end
                _remaining_1759 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_1765 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_1762_new_1788_alt_1819, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, _bucket_1758, _condition_1765, _delta_1746, _start_1747, D, G, ) = kernel_31da9b624999474ea5f887b669a017ff(_bucket_1758, D, _start_1747, _delta_1746, ___D_reached_1762_new_1788_alt_1819, __D_reached_1762_new_1788, __active_1781_alt_1806, _G_stored_1827, _G_stored_1834, G, _remaining_1759, _condition_1765, finch_size(D, 0), finch_size(D, 1))
                _remaining_1759 = glam_release!(_remaining_1759, glam_args)
            end
            _condition_1765 = glam_release!(_condition_1765, glam_args)
            ___D_reached_1762_new_1788_alt_1819 = glam_release!(___D_reached_1762_new_1788_alt_1819, glam_args)
            ___D_reached_1762_new_1788_nnz_count_1823 = glam_release!(___D_reached_1762_new_1788_nnz_count_1823, glam_args)
            __D_reached_1762_new_1788 = glam_release!(__D_reached_1762_new_1788, glam_args)
            __active_1781_alt_1806 = glam_release!(__active_1781_alt_1806, glam_args)
            _G_stored_1827 = glam_release!(_G_stored_1827, glam_args)
            _G_stored_1834 = glam_release!(_G_stored_1834, glam_args)
            _bucket_1758 = glam_release!(_bucket_1758, glam_args)
            _delta_1746 = glam_release!(_delta_1746, glam_args)
            _start_1747 = glam_release!(_start_1747, glam_args)
        else
            _condition_1777 = glam_release!(_condition_1777, glam_args)
            _G_L_1751 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_1754 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _init_arg_1771 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_1772 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_bucket_1748, _G_H_1754, _G_L_1751, _delta_1746, _init_arg_1771, _init_arg_1772, _start_1747, D, ) = kernel_9ced3d3f0d1a4bd3a581f2d676453dd4(_delta_1746, G, D, _D_bucket_1748, _start_1747, _G_L_1751, _G_H_1754, _init_arg_1771, _init_arg_1772, finch_size(G, 0), finch_size(G, 1))
            _D_reached_1770 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1771[]) * Int(_init_arg_1772[]))), Int(_init_arg_1772[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_1771[]) + 1)), zeros(Bool, Int(_init_arg_1771[]) * Int(_init_arg_1772[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_1771[])))
            _init_arg_1771 = glam_release!(_init_arg_1771, glam_args)
            _init_arg_1772 = glam_release!(_init_arg_1772, glam_args)
            _bucket_1766 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_1767 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_1776 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _init_arg_1796 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_1797 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_reached_1770, _G_H_1754, _G_L_1751, _bucket_1766, _condition_1776, _delta_1746, _init_arg_1796, _init_arg_1797, _start_1747, D, ) = kernel_2edfec5c7ab54a789fc26504b4f523bb(_D_bucket_1748, _D_reached_1770, _G_H_1754, _G_L_1751, _delta_1746, _start_1747, D, _bucket_1766, _remaining_1767, _condition_1776, _init_arg_1796, _init_arg_1797)
            _D_bucket_1748 = glam_release!(_D_bucket_1748, glam_args)
            _remaining_1767 = glam_release!(_remaining_1767, glam_args)
            _active_1783 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1796[]) * Int(_init_arg_1797[]))), Int(_init_arg_1797[])), Int(_init_arg_1796[])))
            _init_arg_1796 = glam_release!(_init_arg_1796, glam_args)
            _init_arg_1797 = glam_release!(_init_arg_1797, glam_args)
            __active_1783_nnz_count_1844 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_1783_nnz_count_1844 = glam_release!(__active_1783_nnz_count_1844, glam_args)
            _init_arg_1798 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_1799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _condition_1776, _delta_1746, _init_arg_1798, _init_arg_1799, _start_1747, D, ) = kernel_712f7147f6ac44c0b8787f3680b7c7cc(_D_reached_1770, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _condition_1776, _delta_1746, _start_1747, D, _init_arg_1798, _init_arg_1799)
            _D_reached_1770 = glam_release!(_D_reached_1770, glam_args)
            __D_reached_1770_new_1794 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1798[]) * Int(_init_arg_1799[]))), Int(_init_arg_1799[])), Int(_init_arg_1798[])))
            _init_arg_1798 = glam_release!(_init_arg_1798, glam_args)
            _init_arg_1799 = glam_release!(_init_arg_1799, glam_args)
            ___D_reached_1770_new_1794_nnz_count_1857 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_1841 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_1842 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_1770_new_1794, _G_H_1754, _G_L_1751, _bucket_1766, _condition_1776, _delta_1746, _init_arg_1841, _init_arg_1842, _start_1747, D, ) = kernel_7cc911fc67814fe08359a955ff574283(_active_1783, __D_reached_1770_new_1794, _G_H_1754, _G_L_1751, _bucket_1766, _condition_1776, _delta_1746, _start_1747, D, _init_arg_1841, _init_arg_1842)
            _active_1783 = glam_release!(_active_1783, glam_args)
            __active_1783_alt_1840 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1841[]) * Int(_init_arg_1842[]))), Int(_init_arg_1842[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_1841[]) + 1)), zeros(Bool, Int(_init_arg_1841[]) * Int(_init_arg_1842[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_1841[])))
            _init_arg_1841 = glam_release!(_init_arg_1841, glam_args)
            _init_arg_1842 = glam_release!(_init_arg_1842, glam_args)
            _init_arg_1854 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_1855 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_1770_new_1794, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _condition_1776, _delta_1746, _init_arg_1854, _init_arg_1855, _start_1747, D, ) = kernel_0a8810e207a445e88fde3ee16865433f(__D_reached_1770_new_1794, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _condition_1776, _delta_1746, _start_1747, D, _init_arg_1854, _init_arg_1855)
            ___D_reached_1770_new_1794_alt_1853 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1854[]) * Int(_init_arg_1855[]))), Int(_init_arg_1855[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_1854[]) + 1)), zeros(Bool, Int(_init_arg_1854[]) * Int(_init_arg_1855[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_1854[])))
            _init_arg_1854 = glam_release!(_init_arg_1854, glam_args)
            _init_arg_1855 = glam_release!(_init_arg_1855, glam_args)
            __G_L_1751_stored_1861 = glam_dimension_size(_G_L_1751, 1)
            __G_L_1751_stored_1868 = glam_dimension_size(_G_L_1751, 1)
            while _condition_1776[]
                _condition_1776 = glam_release!(_condition_1776, glam_args)
                _lo_1768 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _hi_1769 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _active_1783 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_1748_prev_1782 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_1795 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_1783_in_dense_1843 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                ___D_reached_1770_new_1794_in_dense_1856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_1783_nnz_count_1844 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_in_dense_1843, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _changed_1795, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __active_1783_nnz_count_1844, ) = kernel_2de55f8cf58f4a59a8999ca34f6f204b(_start_1747, _bucket_1766, _delta_1746, D, ___D_reached_1770_new_1794_alt_1853, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _lo_1768, _hi_1769, _active_1783, __D_bucket_1748_prev_1782, _changed_1795, __active_1783_in_dense_1843, ___D_reached_1770_new_1794_in_dense_1856, __active_1783_nnz_count_1844, finch_size(D, 0), finch_size(D, 1))
                while _changed_1795[]
                    _changed_1795 = glam_release!(_changed_1795, glam_args)
                    ___D_reached_1770_new_1794_in_dense_1856 = glam_release!(___D_reached_1770_new_1794_in_dense_1856, glam_args)
                    if __active_1783_in_dense_1843[]
                        __active_1783_in_dense_1843 = glam_release!(__active_1783_in_dense_1843, glam_args)
                        __active_1783_stored_1859 = glam_nnz(_active_1783, __active_1783_nnz_count_1844, 0)
                        __active_1783_stored_1860 = glam_nnz(_active_1783, __active_1783_nnz_count_1844, 1)
                        ___D_reached_1770_new_1794_est_1862 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_1770_new_1794_use_dense_1858 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_use_dense_1858, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_de4372c88dfd46e99ed394b30ccb6ea4(__active_1783_stored_1859, __active_1783_stored_1860, _G_L_1751, __G_L_1751_stored_1861, __D_reached_1770_new_1794, ___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_est_1862, ___D_reached_1770_new_1794_use_dense_1858)
                        ___D_reached_1770_new_1794_est_1862 = glam_release!(___D_reached_1770_new_1794_est_1862, glam_args)
                        __active_1783_stored_1859 = glam_release!(__active_1783_stored_1859, glam_args)
                        __active_1783_stored_1860 = glam_release!(__active_1783_stored_1860, glam_args)
                        if ___D_reached_1770_new_1794_use_dense_1858[]
                            ___D_reached_1770_new_1794_nnz_count_1857 = glam_release!(___D_reached_1770_new_1794_nnz_count_1857, glam_args)
                            __D_reached_1770_new_1794 = glam_release!(__D_reached_1770_new_1794, glam_args)
                            __D_reached_1770_new_1794 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_1783, 0), finch_size(_G_L_1751, 1), ))
                            ___D_reached_1770_new_1794_nnz_count_1857 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_nnz_count_1857, ) = kernel_6ee8fdce4ca54c03b0ba37f14b73dc60(_active_1783, _G_L_1751, ___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __D_reached_1770_new_1794, ___D_reached_1770_new_1794_nnz_count_1857, finch_size(_active_1783, 0), finch_size(_active_1783, 1), finch_size(_G_L_1751, 1))
                            ___D_reached_1770_new_1794_use_dense_1858 = glam_release!(___D_reached_1770_new_1794_use_dense_1858, glam_args)
                            ___D_reached_1770_new_1794_stored_1863 = glam_nnz(__D_reached_1770_new_1794, ___D_reached_1770_new_1794_nnz_count_1857, 0)
                            ___D_reached_1770_new_1794_stored_1864 = glam_nnz(__D_reached_1770_new_1794, ___D_reached_1770_new_1794_nnz_count_1857, 1)
                            ___D_reached_1770_new_1794_use_dense_1858 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_1770_new_1794_to_sparse_1865 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_to_sparse_1865, ___D_reached_1770_new_1794_use_dense_1858, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_4979f1bb1de14a1b9f80353cdddb7182(___D_reached_1770_new_1794_stored_1863, ___D_reached_1770_new_1794_stored_1864, __D_reached_1770_new_1794, ___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_use_dense_1858, ___D_reached_1770_new_1794_to_sparse_1865)
                            ___D_reached_1770_new_1794_stored_1863 = glam_release!(___D_reached_1770_new_1794_stored_1863, glam_args)
                            ___D_reached_1770_new_1794_stored_1864 = glam_release!(___D_reached_1770_new_1794_stored_1864, glam_args)
                            if ___D_reached_1770_new_1794_to_sparse_1865[]
                                ___D_reached_1770_new_1794_to_sparse_1865 = glam_release!(___D_reached_1770_new_1794_to_sparse_1865, glam_args)
                                ___D_reached_1770_new_1794_alt_1853 = glam_release!(___D_reached_1770_new_1794_alt_1853, glam_args)
                                ___D_reached_1770_new_1794_alt_1853 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1770_new_1794, 0), finch_size(__D_reached_1770_new_1794, 1), ))
                                (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_use_dense_1858, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_758d2bd3a4c3439fbd82acccfcc207ca(__D_reached_1770_new_1794, ___D_reached_1770_new_1794_use_dense_1858, __D_bucket_1748_prev_1782, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_alt_1853, finch_size(__D_reached_1770_new_1794, 0), finch_size(__D_reached_1770_new_1794, 1))
                            else
                                ___D_reached_1770_new_1794_to_sparse_1865 = glam_release!(___D_reached_1770_new_1794_to_sparse_1865, glam_args)
                            end
                        else
                            ___D_reached_1770_new_1794_alt_1853 = glam_release!(___D_reached_1770_new_1794_alt_1853, glam_args)
                            ___D_reached_1770_new_1794_alt_1853 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1783, 0), finch_size(_G_L_1751, 1), ))
                            (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_use_dense_1858, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_74e2bf7b240949aa850ee677b189b263(_active_1783, _G_L_1751, ___D_reached_1770_new_1794_use_dense_1858, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_alt_1853, finch_size(_active_1783, 0), finch_size(_active_1783, 1), finch_size(_G_L_1751, 1))
                        end
                        ___D_reached_1770_new_1794_in_dense_1856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_eded0864381c4c7fb3ccf4f3a7d7db5d(___D_reached_1770_new_1794_use_dense_1858, ___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_in_dense_1856)
                        ___D_reached_1770_new_1794_use_dense_1858 = glam_release!(___D_reached_1770_new_1794_use_dense_1858, glam_args)
                    else
                        __active_1783_in_dense_1843 = glam_release!(__active_1783_in_dense_1843, glam_args)
                        ___active_1783_alt_1840_stored_1867 = glam_dimension_size(__active_1783_alt_1840, 1)
                        ___D_reached_1770_new_1794_est_1869 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_1770_new_1794_use_dense_1866 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_use_dense_1866, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_fa42cc4c905a4412bb908e332302c2b3(__active_1783_alt_1840, ___active_1783_alt_1840_stored_1867, _G_L_1751, __G_L_1751_stored_1868, __D_reached_1770_new_1794, ___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, __G_L_1751_stored_1861, _G_H_1754, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_est_1869, ___D_reached_1770_new_1794_use_dense_1866)
                        ___D_reached_1770_new_1794_est_1869 = glam_release!(___D_reached_1770_new_1794_est_1869, glam_args)
                        ___active_1783_alt_1840_stored_1867 = glam_release!(___active_1783_alt_1840_stored_1867, glam_args)
                        if ___D_reached_1770_new_1794_use_dense_1866[]
                            ___D_reached_1770_new_1794_nnz_count_1857 = glam_release!(___D_reached_1770_new_1794_nnz_count_1857, glam_args)
                            __D_reached_1770_new_1794 = glam_release!(__D_reached_1770_new_1794, glam_args)
                            __D_reached_1770_new_1794 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_1783_alt_1840, 0), finch_size(_G_L_1751, 1), ))
                            ___D_reached_1770_new_1794_nnz_count_1857 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_nnz_count_1857, ) = kernel_53c93fbedd2e493b8d1888bf0c4fb177(__active_1783_alt_1840, _G_L_1751, ___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, __G_L_1751_stored_1861, __G_L_1751_stored_1868, _G_H_1754, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __D_reached_1770_new_1794, ___D_reached_1770_new_1794_nnz_count_1857, finch_size(__active_1783_alt_1840, 0), finch_size(__active_1783_alt_1840, 1), finch_size(_G_L_1751, 1))
                            ___D_reached_1770_new_1794_use_dense_1866 = glam_release!(___D_reached_1770_new_1794_use_dense_1866, glam_args)
                            ___D_reached_1770_new_1794_stored_1870 = glam_nnz(__D_reached_1770_new_1794, ___D_reached_1770_new_1794_nnz_count_1857, 0)
                            ___D_reached_1770_new_1794_stored_1871 = glam_nnz(__D_reached_1770_new_1794, ___D_reached_1770_new_1794_nnz_count_1857, 1)
                            ___D_reached_1770_new_1794_use_dense_1866 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_1770_new_1794_to_sparse_1872 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_to_sparse_1872, ___D_reached_1770_new_1794_use_dense_1866, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_4979f1bb1de14a1b9f80353cdddb7182(___D_reached_1770_new_1794_stored_1870, ___D_reached_1770_new_1794_stored_1871, __D_reached_1770_new_1794, ___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_use_dense_1866, ___D_reached_1770_new_1794_to_sparse_1872)
                            ___D_reached_1770_new_1794_stored_1870 = glam_release!(___D_reached_1770_new_1794_stored_1870, glam_args)
                            ___D_reached_1770_new_1794_stored_1871 = glam_release!(___D_reached_1770_new_1794_stored_1871, glam_args)
                            if ___D_reached_1770_new_1794_to_sparse_1872[]
                                ___D_reached_1770_new_1794_to_sparse_1872 = glam_release!(___D_reached_1770_new_1794_to_sparse_1872, glam_args)
                                ___D_reached_1770_new_1794_alt_1853 = glam_release!(___D_reached_1770_new_1794_alt_1853, glam_args)
                                ___D_reached_1770_new_1794_alt_1853 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1770_new_1794, 0), finch_size(__D_reached_1770_new_1794, 1), ))
                                (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_use_dense_1866, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_758d2bd3a4c3439fbd82acccfcc207ca(__D_reached_1770_new_1794, ___D_reached_1770_new_1794_use_dense_1866, __D_bucket_1748_prev_1782, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_alt_1853, finch_size(__D_reached_1770_new_1794, 0), finch_size(__D_reached_1770_new_1794, 1))
                            else
                                ___D_reached_1770_new_1794_to_sparse_1872 = glam_release!(___D_reached_1770_new_1794_to_sparse_1872, glam_args)
                            end
                        else
                            ___D_reached_1770_new_1794_alt_1853 = glam_release!(___D_reached_1770_new_1794_alt_1853, glam_args)
                            ___D_reached_1770_new_1794_alt_1853 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_1783_alt_1840, 0), finch_size(_G_L_1751, 1), ))
                            (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_use_dense_1866, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_565c20296a1f46a1808c930fe6432864(__active_1783_alt_1840, _G_L_1751, ___D_reached_1770_new_1794_use_dense_1866, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, _G_H_1754, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_alt_1853, finch_size(__active_1783_alt_1840, 0), finch_size(__active_1783_alt_1840, 1), finch_size(_G_L_1751, 1))
                        end
                        ___D_reached_1770_new_1794_in_dense_1856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_eded0864381c4c7fb3ccf4f3a7d7db5d(___D_reached_1770_new_1794_use_dense_1866, ___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_in_dense_1856)
                        ___D_reached_1770_new_1794_use_dense_1866 = glam_release!(___D_reached_1770_new_1794_use_dense_1866, glam_args)
                    end
                    if ___D_reached_1770_new_1794_in_dense_1856[]
                        (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_b598cb41ba2e4638840bec282535cfb6(D, __D_reached_1770_new_1794, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_1770_new_1794_stored_1846 = glam_nnz(__D_reached_1770_new_1794, ___D_reached_1770_new_1794_nnz_count_1857, 0)
                        ___D_reached_1770_new_1794_stored_1847 = glam_nnz(__D_reached_1770_new_1794, ___D_reached_1770_new_1794_nnz_count_1857, 1)
                        __active_1783_est_1848 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_1783_use_dense_1845 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_924b3a40c8614a72b4c872f0c5b867ee(___D_reached_1770_new_1794_stored_1846, ___D_reached_1770_new_1794_stored_1847, _active_1783, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __active_1783_est_1848, __active_1783_use_dense_1845)
                        ___D_reached_1770_new_1794_stored_1846 = glam_release!(___D_reached_1770_new_1794_stored_1846, glam_args)
                        ___D_reached_1770_new_1794_stored_1847 = glam_release!(___D_reached_1770_new_1794_stored_1847, glam_args)
                        __active_1783_est_1848 = glam_release!(__active_1783_est_1848, glam_args)
                        if __active_1783_use_dense_1845[]
                            __active_1783_nnz_count_1844 = glam_release!(__active_1783_nnz_count_1844, glam_args)
                            _active_1783 = glam_release!(_active_1783, glam_args)
                            _active_1783 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_reached_1770_new_1794, 0), finch_size(__D_reached_1770_new_1794, 1), ))
                            __active_1783_nnz_count_1844 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __active_1783_nnz_count_1844, ) = kernel_6c831474a97c4cfca007e836d765ffb0(__D_reached_1770_new_1794, __D_bucket_1748_prev_1782, D, _lo_1768, _hi_1769, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _start_1747, _active_1783, __active_1783_nnz_count_1844, finch_size(__D_reached_1770_new_1794, 0), finch_size(__D_reached_1770_new_1794, 1))
                            __active_1783_use_dense_1845 = glam_release!(__active_1783_use_dense_1845, glam_args)
                            __active_1783_stored_1849 = glam_nnz(_active_1783, __active_1783_nnz_count_1844, 0)
                            __active_1783_stored_1850 = glam_nnz(_active_1783, __active_1783_nnz_count_1844, 1)
                            __active_1783_use_dense_1845 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_1783_to_sparse_1851 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_to_sparse_1851, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_00416a3080b841c783909b652ac4afbd(__active_1783_stored_1849, __active_1783_stored_1850, _active_1783, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __active_1783_use_dense_1845, __active_1783_to_sparse_1851)
                            __active_1783_stored_1849 = glam_release!(__active_1783_stored_1849, glam_args)
                            __active_1783_stored_1850 = glam_release!(__active_1783_stored_1850, glam_args)
                            if __active_1783_to_sparse_1851[]
                                __active_1783_to_sparse_1851 = glam_release!(__active_1783_to_sparse_1851, glam_args)
                                __active_1783_alt_1840 = glam_release!(__active_1783_alt_1840, glam_args)
                                __active_1783_alt_1840 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1783, 0), finch_size(_active_1783, 1), ))
                                (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_d36d6a5b37a244cb88516014675a41a4(_active_1783, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __active_1783_alt_1840, finch_size(_active_1783, 0), finch_size(_active_1783, 1))
                            else
                                __active_1783_to_sparse_1851 = glam_release!(__active_1783_to_sparse_1851, glam_args)
                            end
                        else
                            __active_1783_alt_1840 = glam_release!(__active_1783_alt_1840, glam_args)
                            __active_1783_alt_1840 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1770_new_1794, 0), finch_size(__D_reached_1770_new_1794, 1), ))
                            (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_0d708c313a8340fc9704e2934f7abd08(__D_reached_1770_new_1794, __D_bucket_1748_prev_1782, D, _lo_1768, _hi_1769, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _start_1747, __active_1783_alt_1840, finch_size(__D_reached_1770_new_1794, 0), finch_size(__D_reached_1770_new_1794, 1))
                        end
                    else
                        (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_71e398d1a38d4da8a74a44cbb5d07946(D, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_1770_new_1794_stored_1846 = glam_dimension_size(___D_reached_1770_new_1794_alt_1853, 0)
                        ___D_reached_1770_new_1794_stored_1847 = glam_dimension_size(___D_reached_1770_new_1794_alt_1853, 1)
                        __active_1783_est_1848 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_1783_use_dense_1845 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_924b3a40c8614a72b4c872f0c5b867ee(___D_reached_1770_new_1794_stored_1846, ___D_reached_1770_new_1794_stored_1847, _active_1783, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __active_1783_est_1848, __active_1783_use_dense_1845)
                        ___D_reached_1770_new_1794_stored_1846 = glam_release!(___D_reached_1770_new_1794_stored_1846, glam_args)
                        ___D_reached_1770_new_1794_stored_1847 = glam_release!(___D_reached_1770_new_1794_stored_1847, glam_args)
                        __active_1783_est_1848 = glam_release!(__active_1783_est_1848, glam_args)
                        if __active_1783_use_dense_1845[]
                            __active_1783_nnz_count_1844 = glam_release!(__active_1783_nnz_count_1844, glam_args)
                            _active_1783 = glam_release!(_active_1783, glam_args)
                            _active_1783 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_1770_new_1794_alt_1853, 0), finch_size(___D_reached_1770_new_1794_alt_1853, 1), ))
                            __active_1783_nnz_count_1844 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __active_1783_nnz_count_1844, ) = kernel_eeebc17dd8194420bcb13b125159703d(___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, D, _lo_1768, _hi_1769, ___D_reached_1770_new_1794_in_dense_1856, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _start_1747, _active_1783, __active_1783_nnz_count_1844, finch_size(___D_reached_1770_new_1794_alt_1853, 0), finch_size(___D_reached_1770_new_1794_alt_1853, 1))
                            __active_1783_use_dense_1845 = glam_release!(__active_1783_use_dense_1845, glam_args)
                            __active_1783_stored_1849 = glam_nnz(_active_1783, __active_1783_nnz_count_1844, 0)
                            __active_1783_stored_1850 = glam_nnz(_active_1783, __active_1783_nnz_count_1844, 1)
                            __active_1783_use_dense_1845 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_1783_to_sparse_1851 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_to_sparse_1851, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_00416a3080b841c783909b652ac4afbd(__active_1783_stored_1849, __active_1783_stored_1850, _active_1783, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __active_1783_use_dense_1845, __active_1783_to_sparse_1851)
                            __active_1783_stored_1849 = glam_release!(__active_1783_stored_1849, glam_args)
                            __active_1783_stored_1850 = glam_release!(__active_1783_stored_1850, glam_args)
                            if __active_1783_to_sparse_1851[]
                                __active_1783_to_sparse_1851 = glam_release!(__active_1783_to_sparse_1851, glam_args)
                                __active_1783_alt_1840 = glam_release!(__active_1783_alt_1840, glam_args)
                                __active_1783_alt_1840 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1783, 0), finch_size(_active_1783, 1), ))
                                (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_d36d6a5b37a244cb88516014675a41a4(_active_1783, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __active_1783_alt_1840, finch_size(_active_1783, 0), finch_size(_active_1783, 1))
                            else
                                __active_1783_to_sparse_1851 = glam_release!(__active_1783_to_sparse_1851, glam_args)
                            end
                        else
                            __active_1783_alt_1840 = glam_release!(__active_1783_alt_1840, glam_args)
                            __active_1783_alt_1840 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_1770_new_1794_alt_1853, 0), finch_size(___D_reached_1770_new_1794_alt_1853, 1), ))
                            (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_4dce76e4d28e4640acfb1e35aaf7855d(___D_reached_1770_new_1794_alt_1853, __D_bucket_1748_prev_1782, D, _lo_1768, _hi_1769, ___D_reached_1770_new_1794_in_dense_1856, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _start_1747, __active_1783_alt_1840, finch_size(___D_reached_1770_new_1794_alt_1853, 0), finch_size(___D_reached_1770_new_1794_alt_1853, 1))
                        end
                    end
                    __active_1783_in_dense_1843 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_in_dense_1843, __active_1783_use_dense_1845, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_c18c4abfca574c6cbc972762b643f68d(__active_1783_use_dense_1845, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __active_1783_in_dense_1843)
                    if __active_1783_use_dense_1845[]
                        __active_1783_use_dense_1845 = glam_release!(__active_1783_use_dense_1845, glam_args)
                        _changed_1795 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_in_dense_1843, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _changed_1795, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_1b243e0c5144426b83939030e5ef62ec(_active_1783, D, _lo_1768, _hi_1769, __D_bucket_1748_prev_1782, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_in_dense_1843, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _start_1747, _changed_1795, finch_size(_active_1783, 0), finch_size(_active_1783, 1))
                    else
                        __active_1783_use_dense_1845 = glam_release!(__active_1783_use_dense_1845, glam_args)
                        _changed_1795 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_bucket_1748_prev_1782, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_in_dense_1843, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _changed_1795, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_0b038ca1304944c2be912c21b59be4a4(__active_1783_alt_1840, D, _lo_1768, _hi_1769, __D_bucket_1748_prev_1782, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_in_dense_1843, _G_H_1754, _G_L_1751, _active_1783, _bucket_1766, _delta_1746, _start_1747, _changed_1795, finch_size(__active_1783_alt_1840, 0), finch_size(__active_1783_alt_1840, 1))
                    end
                end
                _changed_1795 = glam_release!(_changed_1795, glam_args)
                __active_1783_in_alt_1852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, __active_1783_in_alt_1852, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_403e6973b6354170bb378560ef74e25e(__active_1783_in_dense_1843, ___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_dense_1856, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __active_1783_in_alt_1852)
                __D_bucket_1748_prev_1782 = glam_release!(__D_bucket_1748_prev_1782, glam_args)
                __active_1783_in_dense_1843 = glam_release!(__active_1783_in_dense_1843, glam_args)
                __active_1783_nnz_count_1844 = glam_release!(__active_1783_nnz_count_1844, glam_args)
                _active_1783 = glam_release!(_active_1783, glam_args)
                if __active_1783_in_alt_1852[]
                    __active_1783_in_alt_1852 = glam_release!(__active_1783_in_alt_1852, glam_args)
                else
                    __active_1783_in_alt_1852 = glam_release!(__active_1783_in_alt_1852, glam_args)
                end
                ___D_reached_1770_new_1794_in_alt_1873 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_1770_new_1794_alt_1853, ___D_reached_1770_new_1794_in_alt_1873, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ) = kernel_37eaee7a5ede4c0b8c43a43c0988e601(___D_reached_1770_new_1794_in_dense_1856, ___D_reached_1770_new_1794_alt_1853, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_in_alt_1873)
                ___D_reached_1770_new_1794_in_dense_1856 = glam_release!(___D_reached_1770_new_1794_in_dense_1856, glam_args)
                if ___D_reached_1770_new_1794_in_alt_1873[]
                    ___D_reached_1770_new_1794_in_alt_1873 = glam_release!(___D_reached_1770_new_1794_in_alt_1873, glam_args)
                    ___D_reached_1770_new_1794_nnz_count_1857 = glam_release!(___D_reached_1770_new_1794_nnz_count_1857, glam_args)
                    __D_reached_1770_new_1794 = glam_release!(__D_reached_1770_new_1794, glam_args)
                    __D_reached_1770_new_1794 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_1770_new_1794_alt_1853, 0), finch_size(___D_reached_1770_new_1794_alt_1853, 1), ))
                    ___D_reached_1770_new_1794_nnz_count_1857 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (___D_reached_1770_new_1794_alt_1853, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, ___D_reached_1770_new_1794_nnz_count_1857, ) = kernel_e2f3b7bdb6cd4560a609a671c8628b42(___D_reached_1770_new_1794_alt_1853, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _delta_1746, _hi_1769, _lo_1768, _start_1747, D, __D_reached_1770_new_1794, ___D_reached_1770_new_1794_nnz_count_1857, finch_size(___D_reached_1770_new_1794_alt_1853, 0), finch_size(___D_reached_1770_new_1794_alt_1853, 1))
                else
                    ___D_reached_1770_new_1794_in_alt_1873 = glam_release!(___D_reached_1770_new_1794_in_alt_1873, glam_args)
                end
                _D_bucket_1748 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_1773 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_1767 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_1776 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_1770_new_1794_alt_1853, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_H_1754, _G_L_1751, _bucket_1766, _condition_1776, _delta_1746, _start_1747, D, ) = kernel_c87db9d2bfb54dceadbbe7d93391c519(D, _lo_1768, _hi_1769, _G_H_1754, _bucket_1766, _start_1747, _delta_1746, ___D_reached_1770_new_1794_alt_1853, __D_reached_1770_new_1794, __G_L_1751_stored_1861, __G_L_1751_stored_1868, __active_1783_alt_1840, _G_L_1751, _D_bucket_1748, _D_reached_heavy_1773, _remaining_1767, _condition_1776, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_1748 = glam_release!(_D_bucket_1748, glam_args)
                _D_reached_heavy_1773 = glam_release!(_D_reached_heavy_1773, glam_args)
                _hi_1769 = glam_release!(_hi_1769, glam_args)
                _lo_1768 = glam_release!(_lo_1768, glam_args)
                _remaining_1767 = glam_release!(_remaining_1767, glam_args)
            end
            _condition_1776 = glam_release!(_condition_1776, glam_args)
            ___D_reached_1770_new_1794_alt_1853 = glam_release!(___D_reached_1770_new_1794_alt_1853, glam_args)
            ___D_reached_1770_new_1794_nnz_count_1857 = glam_release!(___D_reached_1770_new_1794_nnz_count_1857, glam_args)
            __D_reached_1770_new_1794 = glam_release!(__D_reached_1770_new_1794, glam_args)
            __G_L_1751_stored_1861 = glam_release!(__G_L_1751_stored_1861, glam_args)
            __G_L_1751_stored_1868 = glam_release!(__G_L_1751_stored_1868, glam_args)
            __active_1783_alt_1840 = glam_release!(__active_1783_alt_1840, glam_args)
            _G_H_1754 = glam_release!(_G_H_1754, glam_args)
            _G_L_1751 = glam_release!(_G_L_1751, glam_args)
            _bucket_1766 = glam_release!(_bucket_1766, glam_args)
            _delta_1746 = glam_release!(_delta_1746, glam_args)
            _start_1747 = glam_release!(_start_1747, glam_args)
        end
    else
        _condition_1779 = glam_release!(_condition_1779, glam_args)
        _active_1787 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
        _D_prev_1786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_1804 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_1805 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        __active_1787_nnz_count_1878 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_1786, _active_1787, _init_arg_1804, _init_arg_1805, D, G, __active_1787_nnz_count_1878, ) = kernel_824c96d2434f4bccaaf11439e3dddd23(D, D_new, G, _active_1787, _D_prev_1786, _init_arg_1804, _init_arg_1805, __active_1787_nnz_count_1878, finch_size(D, 0), finch_size(D, 1))
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_1800 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1804[]) * Int(_init_arg_1805[]))), Int(_init_arg_1805[])), Int(_init_arg_1804[])))
        _init_arg_1804 = glam_release!(_init_arg_1804, glam_args)
        _init_arg_1805 = glam_release!(_init_arg_1805, glam_args)
        __D_new_new_1800_nnz_count_1893 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_1801 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_1875 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_1876 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_new_new_1800, _D_prev_1786, _active_1787, _changed_1801, _init_arg_1875, _init_arg_1876, D, G, ) = kernel_10da020780bf483aa713d1315dd13750(_active_1787, _D_new_new_1800, _D_prev_1786, D, G, _changed_1801, _init_arg_1875, _init_arg_1876)
        __active_1787_alt_1874 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1875[]) * Int(_init_arg_1876[]))), Int(_init_arg_1876[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_1875[]) + 1)), zeros(Bool, Int(_init_arg_1875[]) * Int(_init_arg_1876[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_1875[])))
        _init_arg_1875 = glam_release!(_init_arg_1875, glam_args)
        _init_arg_1876 = glam_release!(_init_arg_1876, glam_args)
        __active_1787_in_dense_1877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_1890 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_1891 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_1787_alt_1874, __active_1787_in_dense_1877, _D_new_new_1800, _D_prev_1786, _active_1787, _changed_1801, _init_arg_1890, _init_arg_1891, D, G, ) = kernel_d9333655b9fc4ba6aef838f70805c4dc(_D_new_new_1800, __active_1787_alt_1874, _D_prev_1786, _active_1787, _changed_1801, D, G, __active_1787_in_dense_1877, _init_arg_1890, _init_arg_1891)
        __D_new_new_1800_alt_1889 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1890[]) * Int(_init_arg_1891[]))), Int(_init_arg_1891[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_1890[]) + 1)), zeros(Bool, Int(_init_arg_1890[]) * Int(_init_arg_1891[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_1890[])))
        _init_arg_1890 = glam_release!(_init_arg_1890, glam_args)
        _init_arg_1891 = glam_release!(_init_arg_1891, glam_args)
        __D_new_new_1800_in_dense_1892 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_in_dense_1877, _D_new_new_1800, _D_prev_1786, _active_1787, _changed_1801, D, G, ) = kernel_869f410dfb3f4490bb6c6d18dce78ec3(__D_new_new_1800_alt_1889, __active_1787_alt_1874, __active_1787_in_dense_1877, _D_new_new_1800, _D_prev_1786, _active_1787, _changed_1801, D, G, __D_new_new_1800_in_dense_1892)
        _G_stored_1897 = glam_dimension_size(G, 1)
        _G_stored_1904 = glam_dimension_size(G, 1)
        while _changed_1801[]
            _changed_1801 = glam_release!(_changed_1801, glam_args)
            __D_new_new_1800_in_dense_1892 = glam_release!(__D_new_new_1800_in_dense_1892, glam_args)
            if __active_1787_in_dense_1877[]
                __active_1787_in_dense_1877 = glam_release!(__active_1787_in_dense_1877, glam_args)
                __active_1787_stored_1895 = glam_nnz(_active_1787, __active_1787_nnz_count_1878, 0)
                __active_1787_stored_1896 = glam_nnz(_active_1787, __active_1787_nnz_count_1878, 1)
                __D_new_new_1800_est_1898 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __D_new_new_1800_use_dense_1894 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_1800_alt_1889, __D_new_new_1800_use_dense_1894, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_08f69842da5d4bfbbceb07bf6d53127d(__active_1787_stored_1895, __active_1787_stored_1896, G, _G_stored_1897, _D_new_new_1800, __D_new_new_1800_alt_1889, __active_1787_alt_1874, _D_prev_1786, _G_stored_1904, _active_1787, D, __D_new_new_1800_est_1898, __D_new_new_1800_use_dense_1894)
                __D_new_new_1800_est_1898 = glam_release!(__D_new_new_1800_est_1898, glam_args)
                __active_1787_stored_1895 = glam_release!(__active_1787_stored_1895, glam_args)
                __active_1787_stored_1896 = glam_release!(__active_1787_stored_1896, glam_args)
                if __D_new_new_1800_use_dense_1894[]
                    __D_new_new_1800_nnz_count_1893 = glam_release!(__D_new_new_1800_nnz_count_1893, glam_args)
                    _D_new_new_1800 = glam_release!(_D_new_new_1800, glam_args)
                    _D_new_new_1800 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_1787, 0), finch_size(G, 1), ))
                    __D_new_new_1800_nnz_count_1893 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_1800_alt_1889, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, __D_new_new_1800_nnz_count_1893, ) = kernel_4451c230eb87499a8a4135e125ad602c(_active_1787, G, __D_new_new_1800_alt_1889, __active_1787_alt_1874, _D_prev_1786, _G_stored_1897, _G_stored_1904, D, _D_new_new_1800, __D_new_new_1800_nnz_count_1893, finch_size(_active_1787, 0), finch_size(_active_1787, 1), finch_size(G, 1))
                    __D_new_new_1800_use_dense_1894 = glam_release!(__D_new_new_1800_use_dense_1894, glam_args)
                    __D_new_new_1800_stored_1899 = glam_nnz(_D_new_new_1800, __D_new_new_1800_nnz_count_1893, 0)
                    __D_new_new_1800_stored_1900 = glam_nnz(_D_new_new_1800, __D_new_new_1800_nnz_count_1893, 1)
                    __D_new_new_1800_use_dense_1894 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __D_new_new_1800_to_sparse_1901 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_1800_alt_1889, __D_new_new_1800_to_sparse_1901, __D_new_new_1800_use_dense_1894, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_57bd966473a94491a0d1547a6cf1d939(__D_new_new_1800_stored_1899, __D_new_new_1800_stored_1900, _D_new_new_1800, __D_new_new_1800_alt_1889, __active_1787_alt_1874, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, __D_new_new_1800_use_dense_1894, __D_new_new_1800_to_sparse_1901)
                    __D_new_new_1800_stored_1899 = glam_release!(__D_new_new_1800_stored_1899, glam_args)
                    __D_new_new_1800_stored_1900 = glam_release!(__D_new_new_1800_stored_1900, glam_args)
                    if __D_new_new_1800_to_sparse_1901[]
                        __D_new_new_1800_to_sparse_1901 = glam_release!(__D_new_new_1800_to_sparse_1901, glam_args)
                        __D_new_new_1800_alt_1889 = glam_release!(__D_new_new_1800_alt_1889, glam_args)
                        __D_new_new_1800_alt_1889 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_1800, 0), finch_size(_D_new_new_1800, 1), ))
                        (__D_new_new_1800_alt_1889, __D_new_new_1800_use_dense_1894, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_d92556adf59a46bfbb6e109a848bdc09(_D_new_new_1800, __D_new_new_1800_use_dense_1894, __active_1787_alt_1874, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, __D_new_new_1800_alt_1889, finch_size(_D_new_new_1800, 0), finch_size(_D_new_new_1800, 1))
                    else
                        __D_new_new_1800_to_sparse_1901 = glam_release!(__D_new_new_1800_to_sparse_1901, glam_args)
                    end
                else
                    __D_new_new_1800_alt_1889 = glam_release!(__D_new_new_1800_alt_1889, glam_args)
                    __D_new_new_1800_alt_1889 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1787, 0), finch_size(G, 1), ))
                    (__D_new_new_1800_alt_1889, __D_new_new_1800_use_dense_1894, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_49957f599f964884b3b8689ac437eaa4(_active_1787, G, __D_new_new_1800_use_dense_1894, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, D, __D_new_new_1800_alt_1889, finch_size(_active_1787, 0), finch_size(_active_1787, 1), finch_size(G, 1))
                end
                __D_new_new_1800_in_dense_1892 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_14e195f8956b4b8a84dfe9f21218562a(__D_new_new_1800_use_dense_1894, __D_new_new_1800_alt_1889, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, __D_new_new_1800_in_dense_1892)
                __D_new_new_1800_use_dense_1894 = glam_release!(__D_new_new_1800_use_dense_1894, glam_args)
            else
                __active_1787_in_dense_1877 = glam_release!(__active_1787_in_dense_1877, glam_args)
                ___active_1787_alt_1874_stored_1903 = glam_dimension_size(__active_1787_alt_1874, 1)
                __D_new_new_1800_est_1905 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __D_new_new_1800_use_dense_1902 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_1800_alt_1889, __D_new_new_1800_use_dense_1902, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_3558dfaaebed47c69fbd4de2da699f7e(__active_1787_alt_1874, ___active_1787_alt_1874_stored_1903, G, _G_stored_1904, _D_new_new_1800, __D_new_new_1800_alt_1889, _D_prev_1786, _G_stored_1897, _active_1787, D, __D_new_new_1800_est_1905, __D_new_new_1800_use_dense_1902)
                ___active_1787_alt_1874_stored_1903 = glam_release!(___active_1787_alt_1874_stored_1903, glam_args)
                __D_new_new_1800_est_1905 = glam_release!(__D_new_new_1800_est_1905, glam_args)
                if __D_new_new_1800_use_dense_1902[]
                    __D_new_new_1800_nnz_count_1893 = glam_release!(__D_new_new_1800_nnz_count_1893, glam_args)
                    _D_new_new_1800 = glam_release!(_D_new_new_1800, glam_args)
                    _D_new_new_1800 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_1787_alt_1874, 0), finch_size(G, 1), ))
                    __D_new_new_1800_nnz_count_1893 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_1800_alt_1889, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, __D_new_new_1800_nnz_count_1893, ) = kernel_af9f8da4326749248d89669244b64710(__active_1787_alt_1874, G, __D_new_new_1800_alt_1889, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, _D_new_new_1800, __D_new_new_1800_nnz_count_1893, finch_size(__active_1787_alt_1874, 0), finch_size(__active_1787_alt_1874, 1), finch_size(G, 1))
                    __D_new_new_1800_use_dense_1902 = glam_release!(__D_new_new_1800_use_dense_1902, glam_args)
                    __D_new_new_1800_stored_1906 = glam_nnz(_D_new_new_1800, __D_new_new_1800_nnz_count_1893, 0)
                    __D_new_new_1800_stored_1907 = glam_nnz(_D_new_new_1800, __D_new_new_1800_nnz_count_1893, 1)
                    __D_new_new_1800_use_dense_1902 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __D_new_new_1800_to_sparse_1908 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_1800_alt_1889, __D_new_new_1800_to_sparse_1908, __D_new_new_1800_use_dense_1902, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_57bd966473a94491a0d1547a6cf1d939(__D_new_new_1800_stored_1906, __D_new_new_1800_stored_1907, _D_new_new_1800, __D_new_new_1800_alt_1889, __active_1787_alt_1874, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, __D_new_new_1800_use_dense_1902, __D_new_new_1800_to_sparse_1908)
                    __D_new_new_1800_stored_1906 = glam_release!(__D_new_new_1800_stored_1906, glam_args)
                    __D_new_new_1800_stored_1907 = glam_release!(__D_new_new_1800_stored_1907, glam_args)
                    if __D_new_new_1800_to_sparse_1908[]
                        __D_new_new_1800_to_sparse_1908 = glam_release!(__D_new_new_1800_to_sparse_1908, glam_args)
                        __D_new_new_1800_alt_1889 = glam_release!(__D_new_new_1800_alt_1889, glam_args)
                        __D_new_new_1800_alt_1889 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_1800, 0), finch_size(_D_new_new_1800, 1), ))
                        (__D_new_new_1800_alt_1889, __D_new_new_1800_use_dense_1902, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_d92556adf59a46bfbb6e109a848bdc09(_D_new_new_1800, __D_new_new_1800_use_dense_1902, __active_1787_alt_1874, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, __D_new_new_1800_alt_1889, finch_size(_D_new_new_1800, 0), finch_size(_D_new_new_1800, 1))
                    else
                        __D_new_new_1800_to_sparse_1908 = glam_release!(__D_new_new_1800_to_sparse_1908, glam_args)
                    end
                else
                    __D_new_new_1800_alt_1889 = glam_release!(__D_new_new_1800_alt_1889, glam_args)
                    __D_new_new_1800_alt_1889 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_1787_alt_1874, 0), finch_size(G, 1), ))
                    (__D_new_new_1800_alt_1889, __D_new_new_1800_use_dense_1902, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_2a5f63e443d6492e94218ee8e4e6c4fe(__active_1787_alt_1874, G, __D_new_new_1800_use_dense_1902, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, __D_new_new_1800_alt_1889, finch_size(__active_1787_alt_1874, 0), finch_size(__active_1787_alt_1874, 1), finch_size(G, 1))
                end
                __D_new_new_1800_in_dense_1892 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_14e195f8956b4b8a84dfe9f21218562a(__D_new_new_1800_use_dense_1902, __D_new_new_1800_alt_1889, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, __D_new_new_1800_in_dense_1892)
                __D_new_new_1800_use_dense_1902 = glam_release!(__D_new_new_1800_use_dense_1902, glam_args)
            end
            if __D_new_new_1800_in_dense_1892[]
                (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_5b9aeaa5cef944c4a5a9df7bfe0a0045(D, _D_new_new_1800, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, G, finch_size(D, 0), finch_size(D, 1))
                _D_stored_1880 = glam_dimension_size(D, 0)
                _D_stored_1881 = glam_dimension_size(D, 1)
                __D_new_new_1800_stored_1882 = glam_nnz(_D_new_new_1800, __D_new_new_1800_nnz_count_1893, 0)
                __D_new_new_1800_stored_1883 = glam_nnz(_D_new_new_1800, __D_new_new_1800_nnz_count_1893, 1)
                __active_1787_est_1884 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __active_1787_use_dense_1879 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_use_dense_1879, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_0a74829202c94a63baf292c006c58f3b(_D_stored_1880, _D_stored_1881, __D_new_new_1800_stored_1882, __D_new_new_1800_stored_1883, _active_1787, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, D, G, __active_1787_est_1884, __active_1787_use_dense_1879)
                __D_new_new_1800_stored_1882 = glam_release!(__D_new_new_1800_stored_1882, glam_args)
                __D_new_new_1800_stored_1883 = glam_release!(__D_new_new_1800_stored_1883, glam_args)
                __active_1787_est_1884 = glam_release!(__active_1787_est_1884, glam_args)
                _D_stored_1880 = glam_release!(_D_stored_1880, glam_args)
                _D_stored_1881 = glam_release!(_D_stored_1881, glam_args)
                if __active_1787_use_dense_1879[]
                    __active_1787_nnz_count_1878 = glam_release!(__active_1787_nnz_count_1878, glam_args)
                    _active_1787 = glam_release!(_active_1787, glam_args)
                    _active_1787 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_D_new_new_1800, 0), finch_size(_D_new_new_1800, 1), ))
                    __active_1787_nnz_count_1878 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, __active_1787_nnz_count_1878, ) = kernel_7b3f8333ae83479e9d4c805dbef5dbed(_D_new_new_1800, _D_prev_1786, D, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _G_stored_1897, _G_stored_1904, G, _active_1787, __active_1787_nnz_count_1878, finch_size(_D_new_new_1800, 0), finch_size(_D_new_new_1800, 1))
                    __active_1787_use_dense_1879 = glam_release!(__active_1787_use_dense_1879, glam_args)
                    __active_1787_stored_1885 = glam_nnz(_active_1787, __active_1787_nnz_count_1878, 0)
                    __active_1787_stored_1886 = glam_nnz(_active_1787, __active_1787_nnz_count_1878, 1)
                    __active_1787_use_dense_1879 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_1787_to_sparse_1887 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_to_sparse_1887, __active_1787_use_dense_1879, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_6c54edd8a2584cc8970e007b63050c6c(__active_1787_stored_1885, __active_1787_stored_1886, _active_1787, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, D, G, __active_1787_use_dense_1879, __active_1787_to_sparse_1887)
                    __active_1787_stored_1885 = glam_release!(__active_1787_stored_1885, glam_args)
                    __active_1787_stored_1886 = glam_release!(__active_1787_stored_1886, glam_args)
                    if __active_1787_to_sparse_1887[]
                        __active_1787_to_sparse_1887 = glam_release!(__active_1787_to_sparse_1887, glam_args)
                        __active_1787_alt_1874 = glam_release!(__active_1787_alt_1874, glam_args)
                        __active_1787_alt_1874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1787, 0), finch_size(_active_1787, 1), ))
                        (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_use_dense_1879, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_97054c0931d34ba48eb43de8cb8a578c(_active_1787, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_use_dense_1879, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, D, G, __active_1787_alt_1874, finch_size(_active_1787, 0), finch_size(_active_1787, 1))
                    else
                        __active_1787_to_sparse_1887 = glam_release!(__active_1787_to_sparse_1887, glam_args)
                    end
                else
                    __active_1787_alt_1874 = glam_release!(__active_1787_alt_1874, glam_args)
                    __active_1787_alt_1874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_1800, 0), finch_size(_D_new_new_1800, 1), ))
                    (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_use_dense_1879, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_308d388becc040fd8f73fd896824addd(_D_new_new_1800, _D_prev_1786, D, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_use_dense_1879, _G_stored_1897, _G_stored_1904, _active_1787, G, __active_1787_alt_1874, finch_size(_D_new_new_1800, 0), finch_size(_D_new_new_1800, 1))
                end
            else
                (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_df6a7779e7864024806ebd8ab150545c(D, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, G, finch_size(D, 0), finch_size(D, 1))
                _D_stored_1880 = glam_dimension_size(D, 0)
                _D_stored_1881 = glam_dimension_size(D, 1)
                __D_new_new_1800_stored_1882 = glam_dimension_size(__D_new_new_1800_alt_1889, 0)
                __D_new_new_1800_stored_1883 = glam_dimension_size(__D_new_new_1800_alt_1889, 1)
                __active_1787_est_1884 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __active_1787_use_dense_1879 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_use_dense_1879, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_0a74829202c94a63baf292c006c58f3b(_D_stored_1880, _D_stored_1881, __D_new_new_1800_stored_1882, __D_new_new_1800_stored_1883, _active_1787, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, D, G, __active_1787_est_1884, __active_1787_use_dense_1879)
                __D_new_new_1800_stored_1882 = glam_release!(__D_new_new_1800_stored_1882, glam_args)
                __D_new_new_1800_stored_1883 = glam_release!(__D_new_new_1800_stored_1883, glam_args)
                __active_1787_est_1884 = glam_release!(__active_1787_est_1884, glam_args)
                _D_stored_1880 = glam_release!(_D_stored_1880, glam_args)
                _D_stored_1881 = glam_release!(_D_stored_1881, glam_args)
                if __active_1787_use_dense_1879[]
                    __active_1787_nnz_count_1878 = glam_release!(__active_1787_nnz_count_1878, glam_args)
                    _active_1787 = glam_release!(_active_1787, glam_args)
                    _active_1787 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_new_new_1800_alt_1889, 0), finch_size(__D_new_new_1800_alt_1889, 1), ))
                    __active_1787_nnz_count_1878 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, __active_1787_nnz_count_1878, ) = kernel_899f47056f1d41728b71d9aabd9e71f5(__D_new_new_1800_alt_1889, _D_prev_1786, D, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _G_stored_1897, _G_stored_1904, G, _active_1787, __active_1787_nnz_count_1878, finch_size(__D_new_new_1800_alt_1889, 0), finch_size(__D_new_new_1800_alt_1889, 1))
                    __active_1787_use_dense_1879 = glam_release!(__active_1787_use_dense_1879, glam_args)
                    __active_1787_stored_1885 = glam_nnz(_active_1787, __active_1787_nnz_count_1878, 0)
                    __active_1787_stored_1886 = glam_nnz(_active_1787, __active_1787_nnz_count_1878, 1)
                    __active_1787_use_dense_1879 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_1787_to_sparse_1887 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_to_sparse_1887, __active_1787_use_dense_1879, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_6c54edd8a2584cc8970e007b63050c6c(__active_1787_stored_1885, __active_1787_stored_1886, _active_1787, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, D, G, __active_1787_use_dense_1879, __active_1787_to_sparse_1887)
                    __active_1787_stored_1885 = glam_release!(__active_1787_stored_1885, glam_args)
                    __active_1787_stored_1886 = glam_release!(__active_1787_stored_1886, glam_args)
                    if __active_1787_to_sparse_1887[]
                        __active_1787_to_sparse_1887 = glam_release!(__active_1787_to_sparse_1887, glam_args)
                        __active_1787_alt_1874 = glam_release!(__active_1787_alt_1874, glam_args)
                        __active_1787_alt_1874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1787, 0), finch_size(_active_1787, 1), ))
                        (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_use_dense_1879, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_97054c0931d34ba48eb43de8cb8a578c(_active_1787, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_use_dense_1879, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, D, G, __active_1787_alt_1874, finch_size(_active_1787, 0), finch_size(_active_1787, 1))
                    else
                        __active_1787_to_sparse_1887 = glam_release!(__active_1787_to_sparse_1887, glam_args)
                    end
                else
                    __active_1787_alt_1874 = glam_release!(__active_1787_alt_1874, glam_args)
                    __active_1787_alt_1874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_1800_alt_1889, 0), finch_size(__D_new_new_1800_alt_1889, 1), ))
                    (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_use_dense_1879, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_8e908c2c01144819a00c3af3c6695151(__D_new_new_1800_alt_1889, _D_prev_1786, D, __D_new_new_1800_in_dense_1892, __active_1787_use_dense_1879, _D_new_new_1800, _G_stored_1897, _G_stored_1904, _active_1787, G, __active_1787_alt_1874, finch_size(__D_new_new_1800_alt_1889, 0), finch_size(__D_new_new_1800_alt_1889, 1))
                end
            end
            __active_1787_in_dense_1877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_in_dense_1877, __active_1787_use_dense_1879, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, ) = kernel_3621d7efff74414f986b4cc1ec44514f(__active_1787_use_dense_1879, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, D, G, __active_1787_in_dense_1877)
            if __active_1787_use_dense_1879[]
                __active_1787_use_dense_1879 = glam_release!(__active_1787_use_dense_1879, glam_args)
                _changed_1801 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_in_dense_1877, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, _changed_1801, D, G, ) = kernel_36b9306073cf4d8aa419233be8b85c1e(_active_1787, D, _D_prev_1786, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_in_dense_1877, _D_new_new_1800, _G_stored_1897, _G_stored_1904, G, _changed_1801, finch_size(_active_1787, 0), finch_size(_active_1787, 1))
            else
                __active_1787_use_dense_1879 = glam_release!(__active_1787_use_dense_1879, glam_args)
                _changed_1801 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_alt_1874, __active_1787_in_dense_1877, _D_new_new_1800, _D_prev_1786, _G_stored_1897, _G_stored_1904, _active_1787, _changed_1801, D, G, ) = kernel_531f0f87c0274c689fdaae7b1cb755d7(__active_1787_alt_1874, D, _D_prev_1786, __D_new_new_1800_alt_1889, __D_new_new_1800_in_dense_1892, __active_1787_in_dense_1877, _D_new_new_1800, _G_stored_1897, _G_stored_1904, _active_1787, G, _changed_1801, finch_size(__active_1787_alt_1874, 0), finch_size(__active_1787_alt_1874, 1))
            end
        end
        _changed_1801 = glam_release!(_changed_1801, glam_args)
        __active_1787_in_alt_1888 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__D_new_new_1800_in_dense_1892, __active_1787_in_alt_1888, D, ) = kernel_251a44d4a6eb4874a14d6ee62c5fcdfe(__active_1787_in_dense_1877, __D_new_new_1800_in_dense_1892, D, __active_1787_in_alt_1888)
        __D_new_new_1800_alt_1889 = glam_release!(__D_new_new_1800_alt_1889, glam_args)
        __D_new_new_1800_nnz_count_1893 = glam_release!(__D_new_new_1800_nnz_count_1893, glam_args)
        __active_1787_alt_1874 = glam_release!(__active_1787_alt_1874, glam_args)
        __active_1787_in_dense_1877 = glam_release!(__active_1787_in_dense_1877, glam_args)
        __active_1787_nnz_count_1878 = glam_release!(__active_1787_nnz_count_1878, glam_args)
        _D_new_new_1800 = glam_release!(_D_new_new_1800, glam_args)
        _D_prev_1786 = glam_release!(_D_prev_1786, glam_args)
        _G_stored_1897 = glam_release!(_G_stored_1897, glam_args)
        _G_stored_1904 = glam_release!(_G_stored_1904, glam_args)
        _active_1787 = glam_release!(_active_1787, glam_args)
        if __active_1787_in_alt_1888[]
            __active_1787_in_alt_1888 = glam_release!(__active_1787_in_alt_1888, glam_args)
        else
            __active_1787_in_alt_1888 = glam_release!(__active_1787_in_alt_1888, glam_args)
        end
        __D_new_new_1800_in_alt_1909 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__D_new_new_1800_in_alt_1909, D, ) = kernel_f7279b34a38d40aaaf8bef77cd9ba82a(__D_new_new_1800_in_dense_1892, D, __D_new_new_1800_in_alt_1909)
        __D_new_new_1800_in_dense_1892 = glam_release!(__D_new_new_1800_in_dense_1892, glam_args)
        if __D_new_new_1800_in_alt_1909[]
            __D_new_new_1800_in_alt_1909 = glam_release!(__D_new_new_1800_in_alt_1909, glam_args)
        else
            __D_new_new_1800_in_alt_1909 = glam_release!(__D_new_new_1800_in_alt_1909, glam_args)
        end
    end
    return (D, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = multi_source_sssp(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
