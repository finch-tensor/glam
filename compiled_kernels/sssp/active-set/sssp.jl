module Glam_sssp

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#45 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#45, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_60e8343d939d410abe971edf501ad54f_scalars(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

function kernel_60e8343d939d410abe971edf501ad54f(v0, v1, v2)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_60e8343d939d410abe971edf501ad54f_scalars(v0, glam_s_v1, glam_s_v2)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#46 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#46, D, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_4e5a27e8a5be42af926a492f50af181b_scalars(v0,v1,v2,v3)
        v3[] := finch_size(v0,0)
        return v3,v1,v0,v2
    end
end)

function kernel_4e5a27e8a5be42af926a492f50af181b(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_4e5a27e8a5be42af926a492f50af181b_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#52 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#48_nnz_count#56 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#47, #active#48, #init_arg#52, D, G, ##active#48_nnz_count#56
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
    Finch.@finch_kernel function kernel_c54f8134d0fe46929fceec8d69d90ea7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v4 .= Inf
        v7 .= 0
        v5 .= Inf
        for v14 = 1:v8
            let v15 = v0[v14]
                v4[v14] <<Finch.initwrite(Inf)>>= v15
                v7[] += !isequal(v15,Inf)
                v5[v14] <<Finch.initwrite(Inf)>>= v15
            end
        end
        v6[] := finch_size(v2,0)
        return v5,v4,v6,v0,v3,v7
    end
end)

function kernel_c54f8134d0fe46929fceec8d69d90ea7(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_c54f8134d0fe46929fceec8d69d90ea7_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#50 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#54 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_new_new#49, #D_prev#47, #active#48, #changed#50, #init_arg#54, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_1041a12429d3450f9c4c5453d9158544_scalars(v0,v1,v2,v3,v4,v5,v6)
        v5[] := true
        v6[] := finch_size(v0,0)
        return v1,v2,v0,v5,v6,v3,v4
    end
end)

function kernel_1041a12429d3450f9c4c5453d9158544(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_1041a12429d3450f9c4c5453d9158544_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 4
# arguments: #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#50 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#48_in_dense#55 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#65 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#48_alt#53, ##active#48_in_dense#55, #D_new_new#49, #D_prev#47, #active#48, #changed#50, #init_arg#65, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_12330592afd44c9286d5122103c05234_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := true
        v8[] := finch_size(v0,0)
        return v1,v7,v0,v2,v3,v4,v8,v5,v6
    end
end)

function kernel_12330592afd44c9286d5122103c05234(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_12330592afd44c9286d5122103c05234_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 5
# arguments: ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#48_in_dense#55 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#50 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_in_dense#55, #D_new_new#49, #D_prev#47, #active#48, #changed#50, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_240fbf0c19f6414c9fe7a62fadc309bf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_240fbf0c19f6414c9fe7a62fadc309bf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_240fbf0c19f6414c9fe7a62fadc309bf_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 6
# arguments: ##active#48_stored#69 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_est#71 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#49_use_dense#68 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_use_dense#68, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ad672ced1e09448abec3a60039e164ed_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v11[] := (v10[] > (0.04 * finch_size(v3,0)))
        return v4,v11,v5,v3,v6,v2,v7,v8,v9,v1
    end
end)

function kernel_ad672ced1e09448abec3a60039e164ed(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_ad672ced1e09448abec3a60039e164ed_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_nnz_count#67 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#49_alt#64, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G, ##D_new_new#49_nnz_count#67
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_ded5cc2eab914568aeb6d3096d1054a4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v8 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        v8[v20] <<min>>= (v19 + v1[v20,v18])
                    end
                end
            end
        end
        v9 .= 0
        for v21 = 1:v12
            v9[] += !isequal(v8[v21],Inf)
        end
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

function kernel_ded5cc2eab914568aeb6d3096d1054a4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_ded5cc2eab914568aeb6d3096d1054a4_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 8
# arguments: ##D_new_new#49_stored#72 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#49_use_dense#68 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#49_to_sparse#73 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_to_sparse#73, ##D_new_new#49_use_dense#68, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8b28c7e7cb9c4e41982561b95ebb7c02_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := (v0[] > (0.04 * finch_size(v1,0)))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v10[])
        return v2,v11,v10,v3,v1,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_8b28c7e7cb9c4e41982561b95ebb7c02(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_8b28c7e7cb9c4e41982561b95ebb7c02_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_use_dense#68 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_use_dense#68, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
    Finch.@finch_kernel function kernel_bbe852df9dbf426795cc5f08e277339a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    v9[v18] <<Finch.initwrite(Inf)>>= v19
                end
            end
        end
        return v9,v1,v2,v0,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_bbe852df9dbf426795cc5f08e277339a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_bbe852df9dbf426795cc5f08e277339a_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 10
# arguments: #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#49_use_dense#68 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_use_dense#68, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_9bc6950be15f4c42a19e1fdb253f12e7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        let v21 = v1[v20,v18]
                            if !isequal((v19 + v21),Inf)
                                v9[v20] <<min>>= (v19 + v21)
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v3,v4,v5,v6,v7,v0,v8,v1
    end
end)

function kernel_9bc6950be15f4c42a19e1fdb253f12e7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_9bc6950be15f4c42a19e1fdb253f12e7_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 11
# arguments: ##D_new_new#49_use_dense#68 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fc3d584aaa9545e784e9949a0e64c8d6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_fc3d584aaa9545e784e9949a0e64c8d6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_fc3d584aaa9545e784e9949a0e64c8d6_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: ###active#48_alt#53_stored#75 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_est#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#49_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_use_dense#74, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2ede9ab552c34b06b07f23562a6fe501_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v11[] := (v10[] > (0.04 * finch_size(v3,0)))
        return v4,v11,v5,v3,v6,v7,v2,v8,v9,v1
    end
end)

function kernel_2ede9ab552c34b06b07f23562a6fe501(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_2ede9ab552c34b06b07f23562a6fe501_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 13
# arguments: ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_nnz_count#67 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#49_alt#64, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G, ##D_new_new#49_nnz_count#67
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_ff61f46ee1b24a548cb2a6dac0e9a631_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v8 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        v8[v20] <<min>>= (v19 + v1[v20,v18])
                    end
                end
            end
        end
        v9 .= 0
        for v21 = 1:v12
            v9[] += !isequal(v8[v21],Inf)
        end
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

function kernel_ff61f46ee1b24a548cb2a6dac0e9a631(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_ff61f46ee1b24a548cb2a6dac0e9a631_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 14
# arguments: ##D_new_new#49_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#49_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#49_to_sparse#79 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_to_sparse#79, ##D_new_new#49_use_dense#74, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
# reuses kernel_8b28c7e7cb9c4e41982561b95ebb7c02

# block kernel 15
# arguments: #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_use_dense#74, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
# reuses kernel_bbe852df9dbf426795cc5f08e277339a

# block kernel 16
# arguments: ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#49_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_use_dense#74, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_2145347b23f349ca87d2ec4095ef153b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        let v21 = v1[v20,v18]
                            if !isequal((v19 + v21),Inf)
                                v9[v20] <<min>>= (v19 + v21)
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v0,v3,v4,v5,v6,v7,v8,v1
    end
end)

function kernel_2145347b23f349ca87d2ec4095ef153b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_2145347b23f349ca87d2ec4095ef153b_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 17
# arguments: ##D_new_new#49_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
# reuses kernel_fc3d584aaa9545e784e9949a0e64c8d6

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_07364102581b47fc961fa37041983bf0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_07364102581b47fc961fa37041983bf0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_07364102581b47fc961fa37041983bf0_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 19
# arguments: #D_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#49_stored#59 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#48_est#60 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#48_use_dense#57 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_use_dense#57, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4b2f4947f62c469b87e74edac7acea40_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(min(v0[],v1[]),finch_size(v2,0))
        v13[] := (v12[] > (0.04 * finch_size(v2,0)))
        return v3,v4,v5,v13,v6,v7,v8,v9,v2,v10,v11
    end
end)

function kernel_4b2f4947f62c469b87e74edac7acea40(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_4b2f4947f62c469b87e74edac7acea40_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 20
# arguments: #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#48_nnz_count#56 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G, ##active#48_nnz_count#56
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_f7ea2aef2cf4417b8699047f00be35bb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        v10 .= 0
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        v9[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        v10[] += !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                    end
                end
            end
        end
        return v3,v4,v5,v0,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_f7ea2aef2cf4417b8699047f00be35bb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_f7ea2aef2cf4417b8699047f00be35bb_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 21
# arguments: ##active#48_stored#61 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#48_use_dense#57 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_to_sparse#62 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_to_sparse#62, ##active#48_use_dense#57, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b299e5762c8b488f835fa7dbb63d2529_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * finch_size(v1,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v12,v11,v5,v6,v7,v8,v1,v9,v10
    end
end)

function kernel_b299e5762c8b488f835fa7dbb63d2529(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_b299e5762c8b488f835fa7dbb63d2529_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 22
# arguments: #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_use_dense#57 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_use_dense#57, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_2bcc0f42feb646ffb89e06e3c45aff6d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v19 = 1:v11
            let v20 = v0[v19]
                if !isequal(v20,Inf)
                    v10[v19] <<Finch.initwrite(Inf)>>= v20
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v0,v8,v9
    end
end)

function kernel_2bcc0f42feb646ffb89e06e3c45aff6d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_2bcc0f42feb646ffb89e06e3c45aff6d_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 23
# arguments: #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_use_dense#57 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_use_dense#57, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_aff44515be83417aab96243db1a38c4d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        if !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                            v10[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        end
                    end
                end
            end
        end
        return v3,v4,v10,v5,v0,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_aff44515be83417aab96243db1a38c4d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_aff44515be83417aab96243db1a38c4d_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 24
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_9f30d7e46428485084cd4bf8243e1125_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_9f30d7e46428485084cd4bf8243e1125(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_9f30d7e46428485084cd4bf8243e1125_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 25
# arguments: #D_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#49_stored#59 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#48_est#60 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#48_use_dense#57 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_use_dense#57, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
# reuses kernel_4b2f4947f62c469b87e74edac7acea40

# block kernel 26
# arguments: ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#48_nnz_count#56 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G, ##active#48_nnz_count#56
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_5f8cf5aa46e74b88a02c1ab15f18b095_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        v10 .= 0
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        v9[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        v10[] += !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                    end
                end
            end
        end
        return v0,v3,v4,v5,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_5f8cf5aa46e74b88a02c1ab15f18b095(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_5f8cf5aa46e74b88a02c1ab15f18b095_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 27
# arguments: ##active#48_stored#61 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#48_use_dense#57 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_to_sparse#62 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_to_sparse#62, ##active#48_use_dense#57, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
# reuses kernel_b299e5762c8b488f835fa7dbb63d2529

# block kernel 28
# arguments: #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_use_dense#57 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_use_dense#57, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
# reuses kernel_2bcc0f42feb646ffb89e06e3c45aff6d

# block kernel 29
# arguments: ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_use_dense#57 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_use_dense#57, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_5b35f3ba5c034381b010ab8165464094_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        if !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                            v10[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        end
                    end
                end
            end
        end
        return v0,v3,v10,v4,v5,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_5b35f3ba5c034381b010ab8165464094(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_5b35f3ba5c034381b010ab8165464094_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 30
# arguments: ##active#48_use_dense#57 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#48_in_dense#55 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_in_dense#55, ##active#48_use_dense#57, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a69f414440114bb88a57cd2e659e66f6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_a69f414440114bb88a57cd2e659e66f6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_a69f414440114bb88a57cd2e659e66f6_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 31
# arguments: #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#48_in_dense#55 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#50 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_in_dense#55, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, #changed#50, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
    Finch.@finch_kernel function kernel_4550a84ffee64739b9e7494e0500cbdc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v20 = 1:v12
            let v21 = v0[v20]
                if !isequal(v21,Inf)
                    v2[v20] := v1[v20]
                end
                v11[] |= !isequal(v21,Inf)
            end
        end
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

function kernel_4550a84ffee64739b9e7494e0500cbdc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_4550a84ffee64739b9e7494e0500cbdc_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 32
# arguments: ##active#48_alt#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_alt#64 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#48_in_dense#55 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#48 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#50 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_alt#64, ##D_new_new#49_in_dense#66, ##active#48_alt#53, ##active#48_in_dense#55, #D_new_new#49, #D_prev#47, #G_stored#70, #G_stored#76, #active#48, #changed#50, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
    Finch.@finch_kernel function kernel_6ee813ae56584bdb928bdfbc5b1dc45c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v20 = 1:v12
            let v21 = v0[v20]
                if !isequal(v21,Inf)
                    v2[v20] := v1[v20]
                end
                v11[] |= !isequal(v21,Inf)
            end
        end
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

function kernel_6ee813ae56584bdb928bdfbc5b1dc45c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_6ee813ae56584bdb928bdfbc5b1dc45c_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 33
# arguments: ##active#48_in_dense#55 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#48_in_alt#63 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_in_dense#66, ##active#48_in_alt#63, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8c9195085fac4f1bac4e499322a09864_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_8c9195085fac4f1bac4e499322a09864(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_8c9195085fac4f1bac4e499322a09864_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 34
# arguments: ##D_new_new#49_in_dense#66 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#49_in_alt#80 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#49_in_alt#80, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b4ac099258534c358d08280ce3a2077d_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_b4ac099258534c358d08280ce3a2077d(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_b4ac099258534c358d08280ce3a2077d_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function sssp(G, source)
    local _init_arg_45, D, _init_arg_46, D_new, _active_48, _D_prev_47, _init_arg_52, __active_48_nnz_count_56, _D_new_new_49, __D_new_new_49_nnz_count_67, _changed_50, _init_arg_54, __active_48_alt_53, __active_48_in_dense_55, _init_arg_65, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, _G_stored_70, _G_stored_76, __active_48_stored_69, __D_new_new_49_est_71, __D_new_new_49_use_dense_68, __D_new_new_49_stored_72, __D_new_new_49_to_sparse_73, ___active_48_alt_53_stored_75, __D_new_new_49_est_77, __D_new_new_49_use_dense_74, __D_new_new_49_stored_78, __D_new_new_49_to_sparse_79, _D_stored_58, __D_new_new_49_stored_59, __active_48_est_60, __active_48_use_dense_57, __active_48_stored_61, __active_48_to_sparse_62, __active_48_in_alt_63, __D_new_new_49_in_alt_80
    glam_args = (G, source, )
    _init_arg_45 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_45, G, source, ) = kernel_60e8343d939d410abe971edf501ad54f(G, source, _init_arg_45)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_45[]))), Int(_init_arg_45[])))
    _init_arg_45 = glam_release!(_init_arg_45, glam_args)
    _init_arg_46 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_46, D, G, source, ) = kernel_4e5a27e8a5be42af926a492f50af181b(G, D, source, _init_arg_46)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_46[]))), Int(_init_arg_46[])))
    _init_arg_46 = glam_release!(_init_arg_46, glam_args)
    _active_48 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), ))
    _D_prev_47 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), ))
    _init_arg_52 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    __active_48_nnz_count_56 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_D_prev_47, _active_48, _init_arg_52, D, G, __active_48_nnz_count_56, ) = kernel_c54f8134d0fe46929fceec8d69d90ea7(D, source, D_new, G, _active_48, _D_prev_47, _init_arg_52, __active_48_nnz_count_56, finch_size(D, 0))
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_49 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_52[]))), Int(_init_arg_52[])))
    _init_arg_52 = glam_release!(_init_arg_52, glam_args)
    __D_new_new_49_nnz_count_67 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_50 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_54 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_D_new_new_49, _D_prev_47, _active_48, _changed_50, _init_arg_54, D, G, ) = kernel_1041a12429d3450f9c4c5453d9158544(_active_48, _D_new_new_49, _D_prev_47, D, G, _changed_50, _init_arg_54)
    __active_48_alt_53 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_54[]))), Int(_init_arg_54[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_54[])), Finch.PlusOneVector(Int64[])))
    _init_arg_54 = glam_release!(_init_arg_54, glam_args)
    __active_48_in_dense_55 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_65 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__active_48_alt_53, __active_48_in_dense_55, _D_new_new_49, _D_prev_47, _active_48, _changed_50, _init_arg_65, D, G, ) = kernel_12330592afd44c9286d5122103c05234(_D_new_new_49, __active_48_alt_53, _D_prev_47, _active_48, _changed_50, D, G, __active_48_in_dense_55, _init_arg_65)
    __D_new_new_49_alt_64 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_65[]))), Int(_init_arg_65[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_65[])), Finch.PlusOneVector(Int64[])))
    _init_arg_65 = glam_release!(_init_arg_65, glam_args)
    __D_new_new_49_in_dense_66 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_in_dense_55, _D_new_new_49, _D_prev_47, _active_48, _changed_50, D, G, ) = kernel_240fbf0c19f6414c9fe7a62fadc309bf(__D_new_new_49_alt_64, __active_48_alt_53, __active_48_in_dense_55, _D_new_new_49, _D_prev_47, _active_48, _changed_50, D, G, __D_new_new_49_in_dense_66)
    _G_stored_70 = glam_dimension_size(G, 1)
    _G_stored_76 = glam_dimension_size(G, 1)
    while _changed_50[]
        _changed_50 = glam_release!(_changed_50, glam_args)
        __D_new_new_49_in_dense_66 = glam_release!(__D_new_new_49_in_dense_66, glam_args)
        if __active_48_in_dense_55[]
            __active_48_in_dense_55 = glam_release!(__active_48_in_dense_55, glam_args)
            __active_48_stored_69 = glam_nnz(_active_48, __active_48_nnz_count_56, 0)
            __D_new_new_49_est_71 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_49_use_dense_68 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_49_alt_64, __D_new_new_49_use_dense_68, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_ad672ced1e09448abec3a60039e164ed(__active_48_stored_69, G, _G_stored_70, _D_new_new_49, __D_new_new_49_alt_64, __active_48_alt_53, _D_prev_47, _G_stored_76, _active_48, D, __D_new_new_49_est_71, __D_new_new_49_use_dense_68)
            __D_new_new_49_est_71 = glam_release!(__D_new_new_49_est_71, glam_args)
            __active_48_stored_69 = glam_release!(__active_48_stored_69, glam_args)
            if __D_new_new_49_use_dense_68[]
                __D_new_new_49_nnz_count_67 = glam_release!(__D_new_new_49_nnz_count_67, glam_args)
                _D_new_new_49 = glam_release!(_D_new_new_49, glam_args)
                _D_new_new_49 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                __D_new_new_49_nnz_count_67 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_49_alt_64, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, __D_new_new_49_nnz_count_67, ) = kernel_ded5cc2eab914568aeb6d3096d1054a4(_active_48, G, __D_new_new_49_alt_64, __active_48_alt_53, _D_prev_47, _G_stored_70, _G_stored_76, D, _D_new_new_49, __D_new_new_49_nnz_count_67, finch_size(_active_48, 0), finch_size(G, 1))
                __D_new_new_49_use_dense_68 = glam_release!(__D_new_new_49_use_dense_68, glam_args)
                __D_new_new_49_stored_72 = glam_nnz(_D_new_new_49, __D_new_new_49_nnz_count_67, 0)
                __D_new_new_49_use_dense_68 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_49_to_sparse_73 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_49_alt_64, __D_new_new_49_to_sparse_73, __D_new_new_49_use_dense_68, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_8b28c7e7cb9c4e41982561b95ebb7c02(__D_new_new_49_stored_72, _D_new_new_49, __D_new_new_49_alt_64, __active_48_alt_53, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, __D_new_new_49_use_dense_68, __D_new_new_49_to_sparse_73)
                __D_new_new_49_stored_72 = glam_release!(__D_new_new_49_stored_72, glam_args)
                if __D_new_new_49_to_sparse_73[]
                    __D_new_new_49_to_sparse_73 = glam_release!(__D_new_new_49_to_sparse_73, glam_args)
                    __D_new_new_49_alt_64 = glam_release!(__D_new_new_49_alt_64, glam_args)
                    __D_new_new_49_alt_64 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_49, 0), ))
                    (__D_new_new_49_alt_64, __D_new_new_49_use_dense_68, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_bbe852df9dbf426795cc5f08e277339a(_D_new_new_49, __D_new_new_49_use_dense_68, __active_48_alt_53, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, __D_new_new_49_alt_64, finch_size(_D_new_new_49, 0))
                else
                    __D_new_new_49_to_sparse_73 = glam_release!(__D_new_new_49_to_sparse_73, glam_args)
                end
            else
                __D_new_new_49_alt_64 = glam_release!(__D_new_new_49_alt_64, glam_args)
                __D_new_new_49_alt_64 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_49_alt_64, __D_new_new_49_use_dense_68, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_9bc6950be15f4c42a19e1fdb253f12e7(_active_48, G, __D_new_new_49_use_dense_68, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, D, __D_new_new_49_alt_64, finch_size(_active_48, 0), finch_size(G, 1))
            end
            __D_new_new_49_in_dense_66 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_fc3d584aaa9545e784e9949a0e64c8d6(__D_new_new_49_use_dense_68, __D_new_new_49_alt_64, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, __D_new_new_49_in_dense_66)
            __D_new_new_49_use_dense_68 = glam_release!(__D_new_new_49_use_dense_68, glam_args)
        else
            __active_48_in_dense_55 = glam_release!(__active_48_in_dense_55, glam_args)
            ___active_48_alt_53_stored_75 = glam_dimension_size(__active_48_alt_53, 0)
            __D_new_new_49_est_77 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_49_use_dense_74 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_49_alt_64, __D_new_new_49_use_dense_74, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_2ede9ab552c34b06b07f23562a6fe501(___active_48_alt_53_stored_75, G, _G_stored_76, _D_new_new_49, __D_new_new_49_alt_64, __active_48_alt_53, _D_prev_47, _G_stored_70, _active_48, D, __D_new_new_49_est_77, __D_new_new_49_use_dense_74)
            ___active_48_alt_53_stored_75 = glam_release!(___active_48_alt_53_stored_75, glam_args)
            __D_new_new_49_est_77 = glam_release!(__D_new_new_49_est_77, glam_args)
            if __D_new_new_49_use_dense_74[]
                __D_new_new_49_nnz_count_67 = glam_release!(__D_new_new_49_nnz_count_67, glam_args)
                _D_new_new_49 = glam_release!(_D_new_new_49, glam_args)
                _D_new_new_49 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                __D_new_new_49_nnz_count_67 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_49_alt_64, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, __D_new_new_49_nnz_count_67, ) = kernel_ff61f46ee1b24a548cb2a6dac0e9a631(__active_48_alt_53, G, __D_new_new_49_alt_64, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, _D_new_new_49, __D_new_new_49_nnz_count_67, finch_size(__active_48_alt_53, 0), finch_size(G, 1))
                __D_new_new_49_use_dense_74 = glam_release!(__D_new_new_49_use_dense_74, glam_args)
                __D_new_new_49_stored_78 = glam_nnz(_D_new_new_49, __D_new_new_49_nnz_count_67, 0)
                __D_new_new_49_use_dense_74 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_49_to_sparse_79 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_49_alt_64, __D_new_new_49_to_sparse_79, __D_new_new_49_use_dense_74, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_8b28c7e7cb9c4e41982561b95ebb7c02(__D_new_new_49_stored_78, _D_new_new_49, __D_new_new_49_alt_64, __active_48_alt_53, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, __D_new_new_49_use_dense_74, __D_new_new_49_to_sparse_79)
                __D_new_new_49_stored_78 = glam_release!(__D_new_new_49_stored_78, glam_args)
                if __D_new_new_49_to_sparse_79[]
                    __D_new_new_49_to_sparse_79 = glam_release!(__D_new_new_49_to_sparse_79, glam_args)
                    __D_new_new_49_alt_64 = glam_release!(__D_new_new_49_alt_64, glam_args)
                    __D_new_new_49_alt_64 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_49, 0), ))
                    (__D_new_new_49_alt_64, __D_new_new_49_use_dense_74, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_bbe852df9dbf426795cc5f08e277339a(_D_new_new_49, __D_new_new_49_use_dense_74, __active_48_alt_53, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, __D_new_new_49_alt_64, finch_size(_D_new_new_49, 0))
                else
                    __D_new_new_49_to_sparse_79 = glam_release!(__D_new_new_49_to_sparse_79, glam_args)
                end
            else
                __D_new_new_49_alt_64 = glam_release!(__D_new_new_49_alt_64, glam_args)
                __D_new_new_49_alt_64 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_49_alt_64, __D_new_new_49_use_dense_74, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_2145347b23f349ca87d2ec4095ef153b(__active_48_alt_53, G, __D_new_new_49_use_dense_74, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, __D_new_new_49_alt_64, finch_size(__active_48_alt_53, 0), finch_size(G, 1))
            end
            __D_new_new_49_in_dense_66 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_fc3d584aaa9545e784e9949a0e64c8d6(__D_new_new_49_use_dense_74, __D_new_new_49_alt_64, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, __D_new_new_49_in_dense_66)
            __D_new_new_49_use_dense_74 = glam_release!(__D_new_new_49_use_dense_74, glam_args)
        end
        if __D_new_new_49_in_dense_66[]
            (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_07364102581b47fc961fa37041983bf0(D, _D_new_new_49, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, G, finch_size(D, 0))
            _D_stored_58 = glam_dimension_size(D, 0)
            __D_new_new_49_stored_59 = glam_nnz(_D_new_new_49, __D_new_new_49_nnz_count_67, 0)
            __active_48_est_60 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_48_use_dense_57 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_use_dense_57, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_4b2f4947f62c469b87e74edac7acea40(_D_stored_58, __D_new_new_49_stored_59, _active_48, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, D, G, __active_48_est_60, __active_48_use_dense_57)
            __D_new_new_49_stored_59 = glam_release!(__D_new_new_49_stored_59, glam_args)
            __active_48_est_60 = glam_release!(__active_48_est_60, glam_args)
            _D_stored_58 = glam_release!(_D_stored_58, glam_args)
            if __active_48_use_dense_57[]
                __active_48_nnz_count_56 = glam_release!(__active_48_nnz_count_56, glam_args)
                _active_48 = glam_release!(_active_48, glam_args)
                _active_48 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_D_new_new_49, 0), ))
                __active_48_nnz_count_56 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, __active_48_nnz_count_56, ) = kernel_f7ea2aef2cf4417b8699047f00be35bb(_D_new_new_49, _D_prev_47, D, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _G_stored_70, _G_stored_76, G, _active_48, __active_48_nnz_count_56, finch_size(_D_new_new_49, 0))
                __active_48_use_dense_57 = glam_release!(__active_48_use_dense_57, glam_args)
                __active_48_stored_61 = glam_nnz(_active_48, __active_48_nnz_count_56, 0)
                __active_48_use_dense_57 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_48_to_sparse_62 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_to_sparse_62, __active_48_use_dense_57, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_b299e5762c8b488f835fa7dbb63d2529(__active_48_stored_61, _active_48, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, D, G, __active_48_use_dense_57, __active_48_to_sparse_62)
                __active_48_stored_61 = glam_release!(__active_48_stored_61, glam_args)
                if __active_48_to_sparse_62[]
                    __active_48_to_sparse_62 = glam_release!(__active_48_to_sparse_62, glam_args)
                    __active_48_alt_53 = glam_release!(__active_48_alt_53, glam_args)
                    __active_48_alt_53 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_48, 0), ))
                    (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_use_dense_57, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_2bcc0f42feb646ffb89e06e3c45aff6d(_active_48, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_use_dense_57, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, D, G, __active_48_alt_53, finch_size(_active_48, 0))
                else
                    __active_48_to_sparse_62 = glam_release!(__active_48_to_sparse_62, glam_args)
                end
            else
                __active_48_alt_53 = glam_release!(__active_48_alt_53, glam_args)
                __active_48_alt_53 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_49, 0), ))
                (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_use_dense_57, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_aff44515be83417aab96243db1a38c4d(_D_new_new_49, _D_prev_47, D, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_use_dense_57, _G_stored_70, _G_stored_76, _active_48, G, __active_48_alt_53, finch_size(_D_new_new_49, 0))
            end
        else
            (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_9f30d7e46428485084cd4bf8243e1125(D, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, G, finch_size(D, 0))
            _D_stored_58 = glam_dimension_size(D, 0)
            __D_new_new_49_stored_59 = glam_dimension_size(__D_new_new_49_alt_64, 0)
            __active_48_est_60 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_48_use_dense_57 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_use_dense_57, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_4b2f4947f62c469b87e74edac7acea40(_D_stored_58, __D_new_new_49_stored_59, _active_48, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, D, G, __active_48_est_60, __active_48_use_dense_57)
            __D_new_new_49_stored_59 = glam_release!(__D_new_new_49_stored_59, glam_args)
            __active_48_est_60 = glam_release!(__active_48_est_60, glam_args)
            _D_stored_58 = glam_release!(_D_stored_58, glam_args)
            if __active_48_use_dense_57[]
                __active_48_nnz_count_56 = glam_release!(__active_48_nnz_count_56, glam_args)
                _active_48 = glam_release!(_active_48, glam_args)
                _active_48 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_new_new_49_alt_64, 0), ))
                __active_48_nnz_count_56 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, __active_48_nnz_count_56, ) = kernel_5f8cf5aa46e74b88a02c1ab15f18b095(__D_new_new_49_alt_64, _D_prev_47, D, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _G_stored_70, _G_stored_76, G, _active_48, __active_48_nnz_count_56, finch_size(__D_new_new_49_alt_64, 0))
                __active_48_use_dense_57 = glam_release!(__active_48_use_dense_57, glam_args)
                __active_48_stored_61 = glam_nnz(_active_48, __active_48_nnz_count_56, 0)
                __active_48_use_dense_57 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_48_to_sparse_62 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_to_sparse_62, __active_48_use_dense_57, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_b299e5762c8b488f835fa7dbb63d2529(__active_48_stored_61, _active_48, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, D, G, __active_48_use_dense_57, __active_48_to_sparse_62)
                __active_48_stored_61 = glam_release!(__active_48_stored_61, glam_args)
                if __active_48_to_sparse_62[]
                    __active_48_to_sparse_62 = glam_release!(__active_48_to_sparse_62, glam_args)
                    __active_48_alt_53 = glam_release!(__active_48_alt_53, glam_args)
                    __active_48_alt_53 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_48, 0), ))
                    (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_use_dense_57, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_2bcc0f42feb646ffb89e06e3c45aff6d(_active_48, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_use_dense_57, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, D, G, __active_48_alt_53, finch_size(_active_48, 0))
                else
                    __active_48_to_sparse_62 = glam_release!(__active_48_to_sparse_62, glam_args)
                end
            else
                __active_48_alt_53 = glam_release!(__active_48_alt_53, glam_args)
                __active_48_alt_53 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_49_alt_64, 0), ))
                (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_use_dense_57, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_5b35f3ba5c034381b010ab8165464094(__D_new_new_49_alt_64, _D_prev_47, D, __D_new_new_49_in_dense_66, __active_48_use_dense_57, _D_new_new_49, _G_stored_70, _G_stored_76, _active_48, G, __active_48_alt_53, finch_size(__D_new_new_49_alt_64, 0))
            end
        end
        __active_48_in_dense_55 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_in_dense_55, __active_48_use_dense_57, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, ) = kernel_a69f414440114bb88a57cd2e659e66f6(__active_48_use_dense_57, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, D, G, __active_48_in_dense_55)
        if __active_48_use_dense_57[]
            __active_48_use_dense_57 = glam_release!(__active_48_use_dense_57, glam_args)
            _changed_50 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_in_dense_55, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, _changed_50, D, G, ) = kernel_4550a84ffee64739b9e7494e0500cbdc(_active_48, D, _D_prev_47, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_in_dense_55, _D_new_new_49, _G_stored_70, _G_stored_76, G, _changed_50, finch_size(_active_48, 0))
        else
            __active_48_use_dense_57 = glam_release!(__active_48_use_dense_57, glam_args)
            _changed_50 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_alt_53, __active_48_in_dense_55, _D_new_new_49, _D_prev_47, _G_stored_70, _G_stored_76, _active_48, _changed_50, D, G, ) = kernel_6ee813ae56584bdb928bdfbc5b1dc45c(__active_48_alt_53, D, _D_prev_47, __D_new_new_49_alt_64, __D_new_new_49_in_dense_66, __active_48_in_dense_55, _D_new_new_49, _G_stored_70, _G_stored_76, _active_48, G, _changed_50, finch_size(__active_48_alt_53, 0))
        end
    end
    _changed_50 = glam_release!(_changed_50, glam_args)
    __active_48_in_alt_63 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_49_in_dense_66, __active_48_in_alt_63, D, ) = kernel_8c9195085fac4f1bac4e499322a09864(__active_48_in_dense_55, __D_new_new_49_in_dense_66, D, __active_48_in_alt_63)
    __D_new_new_49_alt_64 = glam_release!(__D_new_new_49_alt_64, glam_args)
    __D_new_new_49_nnz_count_67 = glam_release!(__D_new_new_49_nnz_count_67, glam_args)
    __active_48_alt_53 = glam_release!(__active_48_alt_53, glam_args)
    __active_48_in_dense_55 = glam_release!(__active_48_in_dense_55, glam_args)
    __active_48_nnz_count_56 = glam_release!(__active_48_nnz_count_56, glam_args)
    _D_new_new_49 = glam_release!(_D_new_new_49, glam_args)
    _D_prev_47 = glam_release!(_D_prev_47, glam_args)
    _G_stored_70 = glam_release!(_G_stored_70, glam_args)
    _G_stored_76 = glam_release!(_G_stored_76, glam_args)
    _active_48 = glam_release!(_active_48, glam_args)
    if __active_48_in_alt_63[]
        __active_48_in_alt_63 = glam_release!(__active_48_in_alt_63, glam_args)
    else
        __active_48_in_alt_63 = glam_release!(__active_48_in_alt_63, glam_args)
    end
    __D_new_new_49_in_alt_80 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_49_in_alt_80, D, ) = kernel_b4ac099258534c358d08280ce3a2077d(__D_new_new_49_in_dense_66, D, __D_new_new_49_in_alt_80)
    __D_new_new_49_in_dense_66 = glam_release!(__D_new_new_49_in_dense_66, glam_args)
    if __D_new_new_49_in_alt_80[]
        __D_new_new_49_in_alt_80 = glam_release!(__D_new_new_49_in_alt_80, glam_args)
    else
        __D_new_new_49_in_alt_80 = glam_release!(__D_new_new_49_in_alt_80, glam_args)
    end
    return (D, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = sssp(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
