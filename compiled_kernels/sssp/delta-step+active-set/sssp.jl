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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1445 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1445, G, source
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1446 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1446, D, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#1475 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#1476 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#1476, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{true, Bool}(true)
        v5 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_4f5869975bd04266a8e67b07d6c31d4f_scalars(v0,v1,v2,v3,v4,v5,v7,v8)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v4 .= true
        for v10 = 1:v7
            for v11 = 1:v8
                v4[] &= (0 <= v2[v11,v10])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v0,v3,v2
    end
end)

function kernel_4f5869975bd04266a8e67b07d6c31d4f(v0, v1, v2, v3, v4, v5, v7, v8)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{true, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_4f5869975bd04266a8e67b07d6c31d4f_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#1450 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#1447, #init_arg#1450, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
    Finch.@finch_kernel function kernel_c1835600db894289a4e1848a8697f5bb_scalars(v0,v1,v2,v3,v4,v5)
        v2[] := 2.0
        v3 .= Inf
        for v8 = 1:v5
            v3[] <<min>>= v0[v8]
        end
        v4[] := finch_size(v0,0)
        return v2,v4,v3,v0,v1
    end
end)

function kernel_c1835600db894289a4e1848a8697f5bb(v0, v1, v2, v3, v4, v5)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_results = kernel_c1835600db894289a4e1848a8697f5bb_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#1449 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#1457 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#1474 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#1449, #condition#1474, #delta#1447, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{true, Bool}(true)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_5e14f735178e46b19d48ece029e80a0a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= true
        for v11 = 1:v7
            for v12 = 1:v8
                let v13 = v0[v12,v11]
                    v5[] &= Finch.or(isequal(v13,Inf),!((v1[] <= v13)))
                end
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v5[]
        return v2,v6,v1,v3,v4,v0
    end
end)

function kernel_5e14f735178e46b19d48ece029e80a0a(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{true, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_5e14f735178e46b19d48ece029e80a0a_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#1449 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1463 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#1449, #delta#1447, #init_arg#1463, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_342dbc7da373433892151ab012163179_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := finch_size(v0,0)
        return v1,v2,v5,v3,v0,v4
    end
end)

function kernel_342dbc7da373433892151ab012163179(v0, v1, v2, v3, v4, v5)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_342dbc7da373433892151ab012163179_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 6
# arguments: #D_bucket#1449 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#1462 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#1459 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1464 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1487 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_reached#1462, #bucket#1458, #condition#1464, #delta#1447, #init_arg#1487, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_3c2a0ac082134a92ad9ae5a9d76f93a1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        v9[] := finch_size(v0,0)
        return v1,v6,v8,v2,v9,v3,v4,v5
    end
end)

function kernel_3c2a0ac082134a92ad9ae5a9d76f93a1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_3c2a0ac082134a92ad9ae5a9d76f93a1_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: #D_reached#1462 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1464 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1488 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#1478, #bucket#1458, #condition#1464, #delta#1447, #init_arg#1488, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_e1cc3516e5ca43fdaee7389093843988_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8[] := finch_size(v0,0)
        return v1,v2,v3,v4,v8,v5,v6,v7
    end
end)

function kernel_e1cc3516e5ca43fdaee7389093843988(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_e1cc3516e5ca43fdaee7389093843988_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 8
# arguments: #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1464 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1498 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#1462_new#1485, #bucket#1458, #condition#1464, #delta#1447, #init_arg#1498, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_268e9c87099742cb9b6fd9bce0e2ab1e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8[] := finch_size(v0,0)
        return v1,v2,v3,v4,v8,v5,v6,v7
    end
end)

function kernel_268e9c87099742cb9b6fd9bce0e2ab1e(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_268e9c87099742cb9b6fd9bce0e2ab1e_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1464 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1508 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#1462_new#1485, ##active#1478_alt#1497, #bucket#1458, #condition#1464, #delta#1447, #init_arg#1508, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_e0ded18460ee45bbbc7511c62c406aed_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8[] := finch_size(v0,0)
        return v0,v1,v2,v3,v4,v8,v5,v6,v7
    end
end)

function kernel_e0ded18460ee45bbbc7511c62c406aed(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_e0ded18460ee45bbbc7511c62c406aed_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#1486 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1478_in_dense#1499 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1478_nnz_count#1500 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_in_dense#1499, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #changed#1486, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G, ##active#1478_nnz_count#1500
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
    Finch.@finch_kernel function kernel_09527316196541a08025272eff449dd9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v10[] := (v0[] + (v1[] * v2[]))
        v11[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        v17 .= 0
        v13 .= Inf
        for v26 = 1:v18
            let v27 = v3[v26]
                v12[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v27 >= v10[]),(v27 < v11[])),v27,Inf)
                v17[] += !isequal(ifelse(Finch.and((v27 >= v10[]),(v27 < v11[])),v27,Inf),Inf)
                v13[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v27 >= v10[]),(v27 < v11[])),v27,Inf)
            end
        end
        v14[] := true
        v15[] := true
        v16[] := true
        return v4,v16,v13,v5,v6,v15,v7,v8,v12,v1,v14,v2,v11,v10,v0,v3,v9,v17
    end
end)

function kernel_09527316196541a08025272eff449dd9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_09527316196541a08025272eff449dd9_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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

# block kernel 11
# arguments: ##active#1478_stored#1512 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_est#1514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1462_new#1485_use_dense#1511 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_use_dense#1511, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ddf19b00e8f541ee880fc4ca699d0042_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v16[] := (v15[] > (0.04 * finch_size(v3,0)))
        return v4,v16,v5,v3,v6,v2,v7,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

function kernel_ddf19b00e8f541ee880fc4ca699d0042(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_ddf19b00e8f541ee880fc4ca699d0042_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_nnz_count#1510 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1462_new#1485_alt#1507, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G, ###D_reached#1462_new#1485_nnz_count#1510
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_a0817cf7b3134edfbe6b40b504e2f6a9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    for v25 = 1:v17
                        v13[v25] <<min>>= (v24 + v1[v25,v23])
                    end
                end
            end
        end
        v14 .= 0
        for v26 = 1:v17
            v14[] += !isequal(v13[v26],Inf)
        end
        return v2,v3,v13,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

function kernel_a0817cf7b3134edfbe6b40b504e2f6a9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_a0817cf7b3134edfbe6b40b504e2f6a9_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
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

# block kernel 13
# arguments: ###D_reached#1462_new#1485_stored#1515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1462_new#1485_use_dense#1511 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1462_new#1485_to_sparse#1516 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_to_sparse#1516, ###D_reached#1462_new#1485_use_dense#1511, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6a11e82de5774a74bad220b1e2be8a98_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := (v0[] > (0.04 * finch_size(v1,0)))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v2,v16,v15,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_6a11e82de5774a74bad220b1e2be8a98(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_6a11e82de5774a74bad220b1e2be8a98_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 14
# arguments: ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_use_dense#1511 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_use_dense#1511, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_f6d23da9632f4e49be8b1c9354cb22e3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    v14[v23] <<Finch.initwrite(Inf)>>= v24
                end
            end
        end
        return v14,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_f6d23da9632f4e49be8b1c9354cb22e3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_results = kernel_f6d23da9632f4e49be8b1c9354cb22e3_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15)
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

# block kernel 15
# arguments: #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1462_new#1485_use_dense#1511 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_use_dense#1511, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_aa874427640b4fb3b6d25047894c545f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    for v25 = 1:v17
                        let v26 = v1[v25,v23]
                            if !isequal((v24 + v26),Inf)
                                v14[v25] <<min>>= (v24 + v26)
                            end
                        end
                    end
                end
            end
        end
        return v14,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v1
    end
end)

function kernel_aa874427640b4fb3b6d25047894c545f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_aa874427640b4fb3b6d25047894c545f_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v17)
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

# block kernel 16
# arguments: ###D_reached#1462_new#1485_use_dense#1511 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_53ebb0ba3f1e4449a4ecab85b5697d68_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_53ebb0ba3f1e4449a4ecab85b5697d68(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_53ebb0ba3f1e4449a4ecab85b5697d68_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15)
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

# block kernel 17
# arguments: ###active#1478_alt#1497_stored#1518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_est#1520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1462_new#1485_use_dense#1517 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_use_dense#1517, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5af5b0550aae4bdd9999cc2bc0214b22_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v16[] := (v15[] > (0.04 * finch_size(v3,0)))
        return v4,v16,v5,v3,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

function kernel_5af5b0550aae4bdd9999cc2bc0214b22(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_5af5b0550aae4bdd9999cc2bc0214b22_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 18
# arguments: ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_nnz_count#1510 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1462_new#1485_alt#1507, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G, ###D_reached#1462_new#1485_nnz_count#1510
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_7625b889b9164814879a86624b82bf20_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    for v25 = 1:v17
                        v13[v25] <<min>>= (v24 + v1[v25,v23])
                    end
                end
            end
        end
        v14 .= 0
        for v26 = 1:v17
            v14[] += !isequal(v13[v26],Inf)
        end
        return v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

function kernel_7625b889b9164814879a86624b82bf20(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_7625b889b9164814879a86624b82bf20_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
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

# block kernel 19
# arguments: ###D_reached#1462_new#1485_stored#1521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1462_new#1485_use_dense#1517 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1462_new#1485_to_sparse#1522 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_to_sparse#1522, ###D_reached#1462_new#1485_use_dense#1517, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
# reuses kernel_6a11e82de5774a74bad220b1e2be8a98

# block kernel 20
# arguments: ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_use_dense#1517 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_use_dense#1517, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
# reuses kernel_f6d23da9632f4e49be8b1c9354cb22e3

# block kernel 21
# arguments: ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1462_new#1485_use_dense#1517 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_use_dense#1517, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_485d92d872b547728e043f25095bd6bd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    for v25 = 1:v17
                        let v26 = v1[v25,v23]
                            if !isequal((v24 + v26),Inf)
                                v14[v25] <<min>>= (v24 + v26)
                            end
                        end
                    end
                end
            end
        end
        return v14,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

function kernel_485d92d872b547728e043f25095bd6bd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_485d92d872b547728e043f25095bd6bd_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v17)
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

# block kernel 22
# arguments: ###D_reached#1462_new#1485_use_dense#1517 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
# reuses kernel_53ebb0ba3f1e4449a4ecab85b5697d68

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_af6f7176f5bc4c6a83b1d77a0d1b4366_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_af6f7176f5bc4c6a83b1d77a0d1b4366(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_af6f7176f5bc4c6a83b1d77a0d1b4366_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15)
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

# block kernel 24
# arguments: ###D_reached#1462_new#1485_stored#1502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1478_est#1503 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1478_use_dense#1501 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_use_dense#1501, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5675342a0a57455a8d542f95795315eb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(v0[],finch_size(v1,0))
        v17[] := (v16[] > (0.04 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v17,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_5675342a0a57455a8d542f95795315eb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_5675342a0a57455a8d542f95795315eb_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 25
# arguments: ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_nnz_count#1500 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G, ##active#1478_nnz_count#1500
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
    Finch.@finch_kernel function kernel_07169a4a47f64c1cbdce97f099e57c26_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        v15 .= 0
        for v24 = 1:v16
            let v25 = v2[v24]
                let v26 = v1[v24]
                    let v27 = v0[v24]
                        v14[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf)
                        v15[] += !isequal(ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf),Inf)
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

function kernel_07169a4a47f64c1cbdce97f099e57c26(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_07169a4a47f64c1cbdce97f099e57c26_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16)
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

# block kernel 26
# arguments: ##active#1478_stored#1504 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1478_use_dense#1501 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1478_to_sparse#1505 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_to_sparse#1505, ##active#1478_use_dense#1501, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c6d6a7d6c1b644fba3c205f7550dcb24_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * finch_size(v1,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v4,v5,v6,v17,v16,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_c6d6a7d6c1b644fba3c205f7550dcb24(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_c6d6a7d6c1b644fba3c205f7550dcb24_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 27
# arguments: #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_use_dense#1501 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_use_dense#1501, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_7c1f84c096934f54ae39d3ac81ae0f1a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v24 = 1:v16
            let v25 = v0[v24]
                if !isequal(v25,Inf)
                    v15[v24] <<Finch.initwrite(Inf)>>= v25
                end
            end
        end
        return v1,v2,v3,v4,v15,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_7c1f84c096934f54ae39d3ac81ae0f1a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_7c1f84c096934f54ae39d3ac81ae0f1a_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16)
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

# block kernel 28
# arguments: ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1478_use_dense#1501 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_use_dense#1501, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_a39f7b3d9e5d42ba80d681a4b7166a71_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v24 = 1:v16
            let v25 = v2[v24]
                let v26 = v1[v24]
                    let v27 = v0[v24]
                        if !isequal(ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf),Inf)
                            v15[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

function kernel_a39f7b3d9e5d42ba80d681a4b7166a71(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_a39f7b3d9e5d42ba80d681a4b7166a71_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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

# block kernel 29
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_a17482c364b64e36be560eac0903fde8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_a17482c364b64e36be560eac0903fde8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_a17482c364b64e36be560eac0903fde8_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15)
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

# block kernel 30
# arguments: ###D_reached#1462_new#1485_stored#1502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1478_est#1503 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1478_use_dense#1501 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_use_dense#1501, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
# reuses kernel_5675342a0a57455a8d542f95795315eb

# block kernel 31
# arguments: ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_nnz_count#1500 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G, ##active#1478_nnz_count#1500
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
    Finch.@finch_kernel function kernel_1b7a62f942844912ad66a0211a899aa2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        v15 .= 0
        for v24 = 1:v16
            let v25 = v2[v24]
                let v26 = v1[v24]
                    let v27 = v0[v24]
                        v14[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf)
                        v15[] += !isequal(ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf),Inf)
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

function kernel_1b7a62f942844912ad66a0211a899aa2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_1b7a62f942844912ad66a0211a899aa2_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16)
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

# block kernel 32
# arguments: ##active#1478_stored#1504 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1478_use_dense#1501 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1478_to_sparse#1505 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_to_sparse#1505, ##active#1478_use_dense#1501, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
# reuses kernel_c6d6a7d6c1b644fba3c205f7550dcb24

# block kernel 33
# arguments: #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_use_dense#1501 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_use_dense#1501, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
# reuses kernel_7c1f84c096934f54ae39d3ac81ae0f1a

# block kernel 34
# arguments: ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_use_dense#1501 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_use_dense#1501, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_50dcda1593734fa7ab90a15b5542930c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v24 = 1:v16
            let v25 = v2[v24]
                let v26 = v1[v24]
                    let v27 = v0[v24]
                        if !isequal(ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf),Inf)
                            v15[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

function kernel_50dcda1593734fa7ab90a15b5542930c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_50dcda1593734fa7ab90a15b5542930c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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

# block kernel 35
# arguments: ##active#1478_use_dense#1501 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1478_in_dense#1499 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_in_dense#1499, ##active#1478_use_dense#1501, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9b99e53121a14913a075ae0b08fdc3c4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_9b99e53121a14913a075ae0b08fdc3c4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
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
    glam_results = kernel_9b99e53121a14913a075ae0b08fdc3c4_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16)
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

# block kernel 36
# arguments: #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1478_in_dense#1499 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1486 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_in_dense#1499, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #changed#1486, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_cb68f371580a4d39b4b6741e7136babc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v25 = 1:v17
            let v26 = v1[v25]
                let v27 = v0[v25]
                    if !isequal(v27,Inf)
                        v4[v25] := ifelse(Finch.and((v26 >= v2[]),(v26 < v3[])),v26,Inf)
                    end
                    v16[] |= !isequal(v27,Inf)
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v10,v11,v0,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

function kernel_cb68f371580a4d39b4b6741e7136babc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_cb68f371580a4d39b4b6741e7136babc_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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

# block kernel 37
# arguments: ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1449_prev#1477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_in_dense#1499 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1478 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1486 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_bucket#1449_prev#1477, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_in_dense#1499, #G_stored#1513, #G_stored#1519, #active#1478, #bucket#1458, #changed#1486, #delta#1447, #hi#1461, #lo#1460, #start#1448, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_108cc6d00b9b428689f97901183c3938_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v25 = 1:v17
            let v26 = v1[v25]
                let v27 = v0[v25]
                    if !isequal(v27,Inf)
                        v4[v25] := ifelse(Finch.and((v26 >= v2[]),(v26 < v3[])),v26,Inf)
                    end
                    v16[] |= !isequal(v27,Inf)
                end
            end
        end
        return v5,v6,v4,v7,v0,v8,v9,v10,v11,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

function kernel_108cc6d00b9b428689f97901183c3938(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_108cc6d00b9b428689f97901183c3938_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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

# block kernel 38
# arguments: ##active#1478_in_dense#1499 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1478_in_alt#1506 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_dense#1509, ##D_reached#1462_new#1485, ##active#1478_alt#1497, ##active#1478_in_alt#1506, #G_stored#1513, #G_stored#1519, #bucket#1458, #delta#1447, #start#1448, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{Inf, Float64}(Inf)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2ff4d91fe7804361aafb57fa294c55f6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_2ff4d91fe7804361aafb57fa294c55f6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_2ff4d91fe7804361aafb57fa294c55f6_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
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

# block kernel 39
# arguments: ###D_reached#1462_new#1485_in_dense#1509 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1462_new#1485_in_alt#1523 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ###D_reached#1462_new#1485_in_alt#1523, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #bucket#1458, #delta#1447, #start#1448, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{Inf, Float64}(Inf)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_708ea463aee14b48b35221bdf12b32f9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_708ea463aee14b48b35221bdf12b32f9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_708ea463aee14b48b35221bdf12b32f9_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 40
# arguments: ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1462_new#1485_nnz_count#1510 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1462_new#1485_alt#1507, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #bucket#1458, #delta#1447, #start#1448, D, G, ###D_reached#1462_new#1485_nnz_count#1510
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{Inf, Float64}(Inf)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_607e8aafab8c45e2a97cbb4cd6f00f41_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        v10 .= 0
        for v17 = 1:v11
            let v18 = v0[v17]
                v9[v17] <<Finch.initwrite(Inf)>>= v18
                v10[] += !isequal(v18,Inf)
            end
        end
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8,v10
    end
end)

function kernel_607e8aafab8c45e2a97cbb4cd6f00f41(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_607e8aafab8c45e2a97cbb4cd6f00f41_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 41
# arguments: #bucket#1458 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1462_new#1485_alt#1507 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1462_new#1485 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1478_alt#1497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#1459 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1464 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1462_new#1485_alt#1507, ##D_reached#1462_new#1485, ##active#1478_alt#1497, #G_stored#1513, #G_stored#1519, #bucket#1458, #condition#1464, #delta#1447, #start#1448, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{Inf, Float64}(Inf)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
    Finch.@finch_kernel function kernel_607ac63eb1a0461c8c3352a4d1caacdd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v0[] += 1
        v10 .= 0
        for v18 = 1:v12
            let v19 = v1[v18]
                v10[] += Finch.and((v19 >= (v2[] + (v0[] * v3[]))),!isequal(v19,Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v4,v5,v6,v7,v8,v0,v11,v3,v2,v1,v9
    end
end)

function kernel_607ac63eb1a0461c8c3352a4d1caacdd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_607ac63eb1a0461c8c3352a4d1caacdd_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 42
# arguments: #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#1449 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1470 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#1449, #G_H#1454, #G_L#1451, #delta#1447, #init_arg#1470, #start#1448, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_70889fc3df374756b845dc9a9865721f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= Inf
        v6 .= Inf
        for v16 = 1:v8
            for v17 = 1:v9
                let v18 = v1[v17,v16]
                    if !isequal(ifelse(!((v0[] <= v18)),v18,Inf),Inf)
                        v5[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v18)),v18,Inf)
                    end
                    if !isequal(ifelse((v0[] <= v18),v18,Inf),Inf)
                        v6[v17,v16] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v18),v18,Inf)
                    end
                end
            end
        end
        v7[] := finch_size(v2,0)
        return v3,v6,v5,v0,v7,v4,v2
    end
end)

function kernel_70889fc3df374756b845dc9a9865721f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_70889fc3df374756b845dc9a9865721f_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 43
# arguments: #D_bucket#1449 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#1469 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#1466 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1473 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1491 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_reached#1469, #G_H#1454, #G_L#1451, #bucket#1465, #condition#1473, #delta#1447, #init_arg#1491, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_9e2e1337b161403f86167c7c433b3c3d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        v10[] := finch_size(v0,0)
        return v1,v2,v3,v7,v9,v4,v10,v5,v6
    end
end)

function kernel_9e2e1337b161403f86167c7c433b3c3d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_9e2e1337b161403f86167c7c433b3c3d_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 44
# arguments: #D_reached#1469 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1473 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#1492 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #condition#1473, #delta#1447, #init_arg#1492, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_5a6967b2e5ea46e5b611a95da95e4932_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v9,v7,v8
    end
end)

function kernel_5a6967b2e5ea46e5b611a95da95e4932(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_5a6967b2e5ea46e5b611a95da95e4932_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 45
# arguments: #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1473 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#1525 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#1469_new#1489, #G_H#1454, #G_L#1451, #bucket#1465, #condition#1473, #delta#1447, #init_arg#1525, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_674f3c6386b74426b100759f963aa5c7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v9,v7,v8
    end
end)

function kernel_674f3c6386b74426b100759f963aa5c7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_674f3c6386b74426b100759f963aa5c7_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 46
# arguments: ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1473 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#1535 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#1469_new#1489, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #bucket#1465, #condition#1473, #delta#1447, #init_arg#1535, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_0269c15c37af47c8b7af54af71cf7f6c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := finch_size(v0,0)
        return v0,v1,v2,v3,v4,v5,v6,v9,v7,v8
    end
end)

function kernel_0269c15c37af47c8b7af54af71cf7f6c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_0269c15c37af47c8b7af54af71cf7f6c_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 47
# arguments: #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#1490 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1480_in_dense#1526 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1480_nnz_count#1527 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_in_dense#1526, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #changed#1490, #delta#1447, #hi#1468, #lo#1467, #start#1448, D, ##active#1480_nnz_count#1527
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
    Finch.@finch_kernel function kernel_29a0cad9f2da4da68ecfdfb98861e465_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v11[] := (v0[] + (v1[] * v2[]))
        v12[] := (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        v18 .= 0
        v14 .= Inf
        for v29 = 1:v19
            let v30 = v3[v29]
                v13[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v30 >= v11[]),(v30 < v12[])),v30,Inf)
                v18[] += !isequal(ifelse(Finch.and((v30 >= v11[]),(v30 < v12[])),v30,Inf),Inf)
                v14[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v30 >= v11[]),(v30 < v12[])),v30,Inf)
            end
        end
        v15[] := true
        v16[] := true
        v17[] := true
        return v4,v17,v14,v5,v6,v7,v8,v16,v9,v10,v13,v1,v15,v2,v12,v11,v0,v3,v18
    end
end)

function kernel_29a0cad9f2da4da68ecfdfb98861e465(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_29a0cad9f2da4da68ecfdfb98861e465_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19)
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

# block kernel 48
# arguments: ##active#1480_stored#1539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_est#1541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1469_new#1489_use_dense#1538 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_use_dense#1538, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8fbda9b31d344f09aa319479d755c047_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v17[] := (v16[] > (0.04 * finch_size(v3,0)))
        return v4,v17,v5,v3,v2,v6,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_8fbda9b31d344f09aa319479d755c047(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_8fbda9b31d344f09aa319479d755c047_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 49
# arguments: #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_nnz_count#1537 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1469_new#1489_alt#1534, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D, ###D_reached#1469_new#1489_nnz_count#1537
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_9bf60a1deb8146b3825b27ad038a8ccf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        v14[v28] <<min>>= (v27 + v1[v28,v26])
                    end
                end
            end
        end
        v15 .= 0
        for v29 = 1:v18
            v15[] += !isequal(v14[v29],Inf)
        end
        return v2,v3,v14,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_9bf60a1deb8146b3825b27ad038a8ccf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_9bf60a1deb8146b3825b27ad038a8ccf_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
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

# block kernel 50
# arguments: ###D_reached#1469_new#1489_stored#1542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_use_dense#1538 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1469_new#1489_to_sparse#1543 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_to_sparse#1543, ###D_reached#1469_new#1489_use_dense#1538, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d9dcd7db2a964cbc87fe54bf6aff617c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * finch_size(v1,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v17,v16,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_d9dcd7db2a964cbc87fe54bf6aff617c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_d9dcd7db2a964cbc87fe54bf6aff617c_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 51
# arguments: ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_use_dense#1538 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_use_dense#1538, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_b70399e066094db78f9a9bedacd4cbae_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    v15[v26] <<Finch.initwrite(Inf)>>= v27
                end
            end
        end
        return v15,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_b70399e066094db78f9a9bedacd4cbae(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_b70399e066094db78f9a9bedacd4cbae_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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

# block kernel 52
# arguments: #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1469_new#1489_use_dense#1538 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_use_dense#1538, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_eb14c765a0ee4ffd931243567efb3597_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v15[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v7,v8,v1,v0,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_eb14c765a0ee4ffd931243567efb3597(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_eb14c765a0ee4ffd931243567efb3597_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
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

# block kernel 53
# arguments: ###D_reached#1469_new#1489_use_dense#1538 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_765f223cd9284b11a1466c6affb9a1f2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_765f223cd9284b11a1466c6affb9a1f2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_765f223cd9284b11a1466c6affb9a1f2_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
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

# block kernel 54
# arguments: ###active#1480_alt#1524_stored#1545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_est#1547 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1469_new#1489_use_dense#1544 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_use_dense#1544, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fbf1fb8defa843818d6df99321db36ad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v17[] := (v16[] > (0.04 * finch_size(v3,0)))
        return v4,v17,v5,v3,v6,v2,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_fbf1fb8defa843818d6df99321db36ad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_fbf1fb8defa843818d6df99321db36ad_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 55
# arguments: ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_nnz_count#1537 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1469_new#1489_alt#1534, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D, ###D_reached#1469_new#1489_nnz_count#1537
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_0f3ff410795049689288cfda96a51183_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        v14[v28] <<min>>= (v27 + v1[v28,v26])
                    end
                end
            end
        end
        v15 .= 0
        for v29 = 1:v18
            v15[] += !isequal(v14[v29],Inf)
        end
        return v2,v3,v14,v4,v5,v0,v6,v1,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_0f3ff410795049689288cfda96a51183(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_0f3ff410795049689288cfda96a51183_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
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

# block kernel 56
# arguments: ###D_reached#1469_new#1489_stored#1548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_use_dense#1544 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1469_new#1489_to_sparse#1549 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_to_sparse#1549, ###D_reached#1469_new#1489_use_dense#1544, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
# reuses kernel_d9dcd7db2a964cbc87fe54bf6aff617c

# block kernel 57
# arguments: ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_use_dense#1544 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_use_dense#1544, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
# reuses kernel_b70399e066094db78f9a9bedacd4cbae

# block kernel 58
# arguments: ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1469_new#1489_use_dense#1544 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_use_dense#1544, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_19002ab77fd94d87a6f9bda8fb7e992f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v15[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v0,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_19002ab77fd94d87a6f9bda8fb7e992f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_19002ab77fd94d87a6f9bda8fb7e992f_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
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

# block kernel 59
# arguments: ###D_reached#1469_new#1489_use_dense#1544 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
# reuses kernel_765f223cd9284b11a1466c6affb9a1f2

# block kernel 60
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = 1
    Finch.@finch_kernel function kernel_8cea1295e8d04416900060e9f704e5c7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_8cea1295e8d04416900060e9f704e5c7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_8cea1295e8d04416900060e9f704e5c7_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16)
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

# block kernel 61
# arguments: ###D_reached#1469_new#1489_stored#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1480_est#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_use_dense#1528 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_use_dense#1528, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_78eb19309a6f4440ac33066d773e45db_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(v0[],finch_size(v1,0))
        v18[] := (v17[] > (0.04 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v1,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_78eb19309a6f4440ac33066d773e45db(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_78eb19309a6f4440ac33066d773e45db_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 62
# arguments: ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1480_nnz_count#1527 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D, ##active#1480_nnz_count#1527
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
    Finch.@finch_kernel function kernel_54c3d553903745618f00b99ec5eb50a0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        v16 .= 0
        for v27 = 1:v17
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        v15[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf)
                        v16[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf),Inf)
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

function kernel_54c3d553903745618f00b99ec5eb50a0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_54c3d553903745618f00b99ec5eb50a0_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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

# block kernel 63
# arguments: ##active#1480_stored#1531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1480_use_dense#1528 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1480_to_sparse#1532 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_to_sparse#1532, ##active#1480_use_dense#1528, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_97879cb6fe6b4d22afcbaf248840fb32_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * finch_size(v1,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v7,v8,v18,v17,v9,v10,v1,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_97879cb6fe6b4d22afcbaf248840fb32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_97879cb6fe6b4d22afcbaf248840fb32_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 64
# arguments: #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_use_dense#1528 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_use_dense#1528, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_6fa4631a7c2047c39348b32b6f4c2ac7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v27 = 1:v17
            let v28 = v0[v27]
                if !isequal(v28,Inf)
                    v16[v27] <<Finch.initwrite(Inf)>>= v28
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v16,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_6fa4631a7c2047c39348b32b6f4c2ac7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_results = kernel_6fa4631a7c2047c39348b32b6f4c2ac7_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17)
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

# block kernel 65
# arguments: ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_use_dense#1528 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_use_dense#1528, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_2ee64d94d0f74b69bd78a7554d5576bf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v27 = 1:v17
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        if !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf),Inf)
                            v16[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

function kernel_2ee64d94d0f74b69bd78a7554d5576bf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_2ee64d94d0f74b69bd78a7554d5576bf_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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

# block kernel 66
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = 1
    Finch.@finch_kernel function kernel_9c76903e5ac64377aee7407b6dae6100_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_9c76903e5ac64377aee7407b6dae6100(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_9c76903e5ac64377aee7407b6dae6100_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16)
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

# block kernel 67
# arguments: ###D_reached#1469_new#1489_stored#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1480_est#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_use_dense#1528 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_use_dense#1528, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
# reuses kernel_78eb19309a6f4440ac33066d773e45db

# block kernel 68
# arguments: ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1480_nnz_count#1527 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D, ##active#1480_nnz_count#1527
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
    Finch.@finch_kernel function kernel_c2e4440bca0f49d7b320eef109aebb61_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        v16 .= 0
        for v27 = 1:v17
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        v15[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf)
                        v16[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf),Inf)
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

function kernel_c2e4440bca0f49d7b320eef109aebb61(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_c2e4440bca0f49d7b320eef109aebb61_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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

# block kernel 69
# arguments: ##active#1480_stored#1531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1480_use_dense#1528 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1480_to_sparse#1532 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_to_sparse#1532, ##active#1480_use_dense#1528, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
# reuses kernel_97879cb6fe6b4d22afcbaf248840fb32

# block kernel 70
# arguments: #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_use_dense#1528 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_use_dense#1528, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
# reuses kernel_6fa4631a7c2047c39348b32b6f4c2ac7

# block kernel 71
# arguments: ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_use_dense#1528 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_use_dense#1528, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_85b7612160324bd6843388ed019cd4e2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v27 = 1:v17
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        if !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf),Inf)
                            v16[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

function kernel_85b7612160324bd6843388ed019cd4e2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_85b7612160324bd6843388ed019cd4e2_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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

# block kernel 72
# arguments: ##active#1480_use_dense#1528 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1480_in_dense#1526 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_in_dense#1526, ##active#1480_use_dense#1528, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_bb1345b818294439a756b8b237e6b748_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_bb1345b818294439a756b8b237e6b748(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_bb1345b818294439a756b8b237e6b748_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17)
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

# block kernel 73
# arguments: #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1480_in_dense#1526 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#1490 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_in_dense#1526, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #changed#1490, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
    Finch.@finch_kernel function kernel_0fab0187ef1e476e82b18f057f481aab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            let v29 = v1[v28]
                let v30 = v0[v28]
                    if !isequal(v30,Inf)
                        v4[v28] := ifelse(Finch.and((v29 >= v2[]),(v29 < v3[])),v29,Inf)
                    end
                    v17[] |= !isequal(v30,Inf)
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v10,v11,v12,v13,v0,v14,v17,v15,v3,v2,v16,v1
    end
end)

function kernel_0fab0187ef1e476e82b18f057f481aab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_0fab0187ef1e476e82b18f057f481aab_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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

# block kernel 74
# arguments: ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1449_prev#1479 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_in_dense#1526 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#1490 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_bucket#1449_prev#1479, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_in_dense#1526, #G_H#1454, #G_L#1451, #active#1480, #bucket#1465, #changed#1490, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
    Finch.@finch_kernel function kernel_21f2348e53e34b6b8063967a18bf9241_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            let v29 = v1[v28]
                let v30 = v0[v28]
                    if !isequal(v30,Inf)
                        v4[v28] := ifelse(Finch.and((v29 >= v2[]),(v29 < v3[])),v29,Inf)
                    end
                    v17[] |= !isequal(v30,Inf)
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v0,v10,v11,v12,v13,v14,v17,v15,v3,v2,v16,v1
    end
end)

function kernel_21f2348e53e34b6b8063967a18bf9241(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_21f2348e53e34b6b8063967a18bf9241_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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

# block kernel 75
# arguments: ##active#1480_in_dense#1526 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1480_in_alt#1533 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_dense#1536, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, ##active#1480_in_alt#1533, #G_H#1454, #G_L#1451, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6337cac1a95643ccb6a0581e7b4234d8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_6337cac1a95643ccb6a0581e7b4234d8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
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
    glam_results = kernel_6337cac1a95643ccb6a0581e7b4234d8_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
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

# block kernel 76
# arguments: ###D_reached#1469_new#1489_in_dense#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_in_alt#1550 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ###D_reached#1469_new#1489_in_alt#1550, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_59b31ebbf6e4411dbe1a858865f5c53b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_59b31ebbf6e4411dbe1a858865f5c53b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_59b31ebbf6e4411dbe1a858865f5c53b_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14)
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

# block kernel 77
# arguments: ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1469_new#1489_nnz_count#1537 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#1469_new#1489_alt#1534, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #bucket#1465, #delta#1447, #hi#1468, #lo#1467, #start#1448, D, ###D_reached#1469_new#1489_nnz_count#1537
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{Inf, Float64}(Inf)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_73d5727a27334b0eb787b362d785f939_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        v13 .= 0
        for v22 = 1:v14
            let v23 = v0[v22]
                v12[v22] <<Finch.initwrite(Inf)>>= v23
                v13[] += !isequal(v23,Inf)
            end
        end
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13
    end
end)

function kernel_73d5727a27334b0eb787b362d785f939(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_73d5727a27334b0eb787b362d785f939_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14)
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

# block kernel 78
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#1454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1465 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#1448 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#1447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1469_new#1489_alt#1534 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1469_new#1489 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1451_stored#1540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1451_stored#1546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1480_alt#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#1451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#1449 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#1471 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#1466 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1473 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1469_new#1489_alt#1534, ##D_reached#1469_new#1489, ##G_L#1451_stored#1540, ##G_L#1451_stored#1546, ##active#1480_alt#1524, #G_H#1454, #G_L#1451, #bucket#1465, #condition#1473, #delta#1447, #start#1448, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_f297dc3042424768854f1285eba03488_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= Inf
        for v27 = 1:v17
            let v28 = v0[v27]
                v13[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v28 >= v1[]),(v28 < v2[])),v28,Inf)
            end
        end
        v14 .= Inf
        for v29 = 1:v17
            let v30 = v13[v29]
                if !isequal(v30,Inf)
                    for v31 = 1:v17
                        let v32 = v3[v31,v29]
                            if !isequal((v30 + v32),Inf)
                                v14[v31] <<min>>= (v30 + v32)
                            end
                        end
                    end
                end
            end
        end
        for v33 = 1:v17
            v0[v33] <<min>>= v14[v33]
        end
        v4[] += 1
        v15 .= 0
        for v34 = 1:v17
            let v35 = v0[v34]
                v15[] += Finch.and((v35 >= (v5[] + (v4[] * v6[]))),!isequal(v35,Inf))
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v7,v8,v9,v10,v11,v3,v12,v4,v16,v6,v5,v0
    end
end)

function kernel_f297dc3042424768854f1285eba03488(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_f297dc3042424768854f1285eba03488_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17)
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

# block kernel 79
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#1496 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#1484_nnz_count#1554 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#1483, #active#1484, #init_arg#1496, D, G, ##active#1484_nnz_count#1554
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
    Finch.@finch_kernel function kernel_2f7211a1c5bf46c796fc6b5d1827f91e_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v3 .= Inf
        v6 .= 0
        v4 .= Inf
        for v13 = 1:v7
            let v14 = v0[v13]
                v3[v13] <<Finch.initwrite(Inf)>>= v14
                v6[] += !isequal(v14,Inf)
                v4[v13] <<Finch.initwrite(Inf)>>= v14
            end
        end
        v5[] := finch_size(v1,0)
        return v4,v3,v5,v0,v2,v6
    end
end)

function kernel_2f7211a1c5bf46c796fc6b5d1827f91e(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_2f7211a1c5bf46c796fc6b5d1827f91e_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 80
# arguments: #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1494 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1552 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_new_new#1493, #D_prev#1483, #active#1484, #changed#1494, #init_arg#1552, D, G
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

# block kernel 81
# arguments: #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#1494 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1484_in_dense#1553 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1563 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#1484_alt#1551, ##active#1484_in_dense#1553, #D_new_new#1493, #D_prev#1483, #active#1484, #changed#1494, #init_arg#1563, D, G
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

# block kernel 82
# arguments: ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1484_in_dense#1553 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#1494 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_in_dense#1553, #D_new_new#1493, #D_prev#1483, #active#1484, #changed#1494, D, G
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

# block kernel 83
# arguments: ##active#1484_stored#1567 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_est#1569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1493_use_dense#1566 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_use_dense#1566, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 84
# arguments: #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_nnz_count#1565 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#1493_alt#1562, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G, ##D_new_new#1493_nnz_count#1565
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

# block kernel 85
# arguments: ##D_new_new#1493_stored#1570 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1493_use_dense#1566 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1493_to_sparse#1571 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_to_sparse#1571, ##D_new_new#1493_use_dense#1566, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 86
# arguments: #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_use_dense#1566 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_use_dense#1566, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 87
# arguments: #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1493_use_dense#1566 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_use_dense#1566, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 88
# arguments: ##D_new_new#1493_use_dense#1566 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 89
# arguments: ###active#1484_alt#1551_stored#1573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_est#1575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1493_use_dense#1572 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_use_dense#1572, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 90
# arguments: ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_nnz_count#1565 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#1493_alt#1562, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G, ##D_new_new#1493_nnz_count#1565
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

# block kernel 91
# arguments: ##D_new_new#1493_stored#1576 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1493_use_dense#1572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1493_to_sparse#1577 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_to_sparse#1577, ##D_new_new#1493_use_dense#1572, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
# reuses kernel_8b28c7e7cb9c4e41982561b95ebb7c02

# block kernel 92
# arguments: #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_use_dense#1572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_use_dense#1572, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
# reuses kernel_bbe852df9dbf426795cc5f08e277339a

# block kernel 93
# arguments: ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1493_use_dense#1572 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_use_dense#1572, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 94
# arguments: ##D_new_new#1493_use_dense#1572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
# reuses kernel_fc3d584aaa9545e784e9949a0e64c8d6

# block kernel 95
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 96
# arguments: #D_stored#1556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1493_stored#1557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1484_est#1558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1484_use_dense#1555 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_use_dense#1555, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 97
# arguments: #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1484_nnz_count#1554 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G, ##active#1484_nnz_count#1554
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

# block kernel 98
# arguments: ##active#1484_stored#1559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1484_use_dense#1555 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_to_sparse#1560 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_to_sparse#1560, ##active#1484_use_dense#1555, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 99
# arguments: #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_use_dense#1555 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_use_dense#1555, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 100
# arguments: #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_use_dense#1555 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_use_dense#1555, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 101
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 102
# arguments: #D_stored#1556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1493_stored#1557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1484_est#1558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1484_use_dense#1555 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_use_dense#1555, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
# reuses kernel_4b2f4947f62c469b87e74edac7acea40

# block kernel 103
# arguments: ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1484_nnz_count#1554 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G, ##active#1484_nnz_count#1554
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

# block kernel 104
# arguments: ##active#1484_stored#1559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1484_use_dense#1555 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_to_sparse#1560 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_to_sparse#1560, ##active#1484_use_dense#1555, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
# reuses kernel_b299e5762c8b488f835fa7dbb63d2529

# block kernel 105
# arguments: #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_use_dense#1555 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_use_dense#1555, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
# reuses kernel_2bcc0f42feb646ffb89e06e3c45aff6d

# block kernel 106
# arguments: ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_use_dense#1555 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_use_dense#1555, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 107
# arguments: ##active#1484_use_dense#1555 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1484_in_dense#1553 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_in_dense#1553, ##active#1484_use_dense#1555, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, D, G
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

# block kernel 108
# arguments: #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1484_in_dense#1553 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1494 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_in_dense#1553, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, #changed#1494, D, G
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

# block kernel 109
# arguments: ##active#1484_alt#1551 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_alt#1562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1484_in_dense#1553 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1493 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1484 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1494 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_alt#1562, ##D_new_new#1493_in_dense#1564, ##active#1484_alt#1551, ##active#1484_in_dense#1553, #D_new_new#1493, #D_prev#1483, #G_stored#1568, #G_stored#1574, #active#1484, #changed#1494, D, G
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

# block kernel 110
# arguments: ##active#1484_in_dense#1553 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1484_in_alt#1561 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_in_dense#1564, ##active#1484_in_alt#1561, D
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

# block kernel 111
# arguments: ##D_new_new#1493_in_dense#1564 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1493_in_alt#1578 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1493_in_alt#1578, D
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
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function sssp(G, source)
    local _init_arg_1445, D, _init_arg_1446, D_new, _ok_1475, _condition_1476, _delta_1447, _start_1448, _init_arg_1450, _D_bucket_1449, _ok_1457, _condition_1474, _init_arg_1463, _D_reached_1462, _bucket_1458, _remaining_1459, _condition_1464, _init_arg_1487, _active_1478, __active_1478_nnz_count_1500, _init_arg_1488, __D_reached_1462_new_1485, ___D_reached_1462_new_1485_nnz_count_1510, _init_arg_1498, __active_1478_alt_1497, _init_arg_1508, ___D_reached_1462_new_1485_alt_1507, _G_stored_1513, _G_stored_1519, _lo_1460, _hi_1461, __D_bucket_1449_prev_1477, _changed_1486, __active_1478_in_dense_1499, ___D_reached_1462_new_1485_in_dense_1509, __active_1478_stored_1512, ___D_reached_1462_new_1485_est_1514, ___D_reached_1462_new_1485_use_dense_1511, ___D_reached_1462_new_1485_stored_1515, ___D_reached_1462_new_1485_to_sparse_1516, ___active_1478_alt_1497_stored_1518, ___D_reached_1462_new_1485_est_1520, ___D_reached_1462_new_1485_use_dense_1517, ___D_reached_1462_new_1485_stored_1521, ___D_reached_1462_new_1485_to_sparse_1522, ___D_reached_1462_new_1485_stored_1502, __active_1478_est_1503, __active_1478_use_dense_1501, __active_1478_stored_1504, __active_1478_to_sparse_1505, __active_1478_in_alt_1506, ___D_reached_1462_new_1485_in_alt_1523, _G_L_1451, _G_H_1454, _init_arg_1470, _D_reached_1469, _bucket_1465, _remaining_1466, _condition_1473, _init_arg_1491, _active_1480, __active_1480_nnz_count_1527, _init_arg_1492, __D_reached_1469_new_1489, ___D_reached_1469_new_1489_nnz_count_1537, _init_arg_1525, __active_1480_alt_1524, _init_arg_1535, ___D_reached_1469_new_1489_alt_1534, __G_L_1451_stored_1540, __G_L_1451_stored_1546, _lo_1467, _hi_1468, __D_bucket_1449_prev_1479, _changed_1490, __active_1480_in_dense_1526, ___D_reached_1469_new_1489_in_dense_1536, __active_1480_stored_1539, ___D_reached_1469_new_1489_est_1541, ___D_reached_1469_new_1489_use_dense_1538, ___D_reached_1469_new_1489_stored_1542, ___D_reached_1469_new_1489_to_sparse_1543, ___active_1480_alt_1524_stored_1545, ___D_reached_1469_new_1489_est_1547, ___D_reached_1469_new_1489_use_dense_1544, ___D_reached_1469_new_1489_stored_1548, ___D_reached_1469_new_1489_to_sparse_1549, ___D_reached_1469_new_1489_stored_1529, __active_1480_est_1530, __active_1480_use_dense_1528, __active_1480_stored_1531, __active_1480_to_sparse_1532, __active_1480_in_alt_1533, ___D_reached_1469_new_1489_in_alt_1550, _D_reached_heavy_1471, _active_1484, _D_prev_1483, _init_arg_1496, __active_1484_nnz_count_1554, _D_new_new_1493, __D_new_new_1493_nnz_count_1565, _changed_1494, _init_arg_1552, __active_1484_alt_1551, __active_1484_in_dense_1553, _init_arg_1563, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, _G_stored_1568, _G_stored_1574, __active_1484_stored_1567, __D_new_new_1493_est_1569, __D_new_new_1493_use_dense_1566, __D_new_new_1493_stored_1570, __D_new_new_1493_to_sparse_1571, ___active_1484_alt_1551_stored_1573, __D_new_new_1493_est_1575, __D_new_new_1493_use_dense_1572, __D_new_new_1493_stored_1576, __D_new_new_1493_to_sparse_1577, _D_stored_1556, __D_new_new_1493_stored_1557, __active_1484_est_1558, __active_1484_use_dense_1555, __active_1484_stored_1559, __active_1484_to_sparse_1560, __active_1484_in_alt_1561, __D_new_new_1493_in_alt_1578
    glam_args = (G, source, )
    _init_arg_1445 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1445, G, source, ) = kernel_60e8343d939d410abe971edf501ad54f(G, source, _init_arg_1445)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1445[]))), Int(_init_arg_1445[])))
    _init_arg_1445 = glam_release!(_init_arg_1445, glam_args)
    _init_arg_1446 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1446, D, G, source, ) = kernel_4e5a27e8a5be42af926a492f50af181b(G, D, source, _init_arg_1446)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1446[]))), Int(_init_arg_1446[])))
    _init_arg_1446 = glam_release!(_init_arg_1446, glam_args)
    _ok_1475 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_1476 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_1476, D, D_new, G, ) = kernel_4f5869975bd04266a8e67b07d6c31d4f(D, source, G, D_new, _ok_1475, _condition_1476, finch_size(G, 0), finch_size(G, 1))
    _ok_1475 = glam_release!(_ok_1475, glam_args)
    if _condition_1476[]
        _condition_1476 = glam_release!(_condition_1476, glam_args)
        _delta_1447 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_1448 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_1450 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_1447, _init_arg_1450, _start_1448, D, G, ) = kernel_c1835600db894289a4e1848a8697f5bb(D, G, _delta_1447, _start_1448, _init_arg_1450, finch_size(D, 0))
        D_new = glam_release!(D_new, glam_args)
        _D_bucket_1449 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1450[]))), Int(_init_arg_1450[])))
        _init_arg_1450 = glam_release!(_init_arg_1450, glam_args)
        _ok_1457 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_1474 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_1449, _condition_1474, _delta_1447, _start_1448, D, G, ) = kernel_5e14f735178e46b19d48ece029e80a0a(G, _delta_1447, _D_bucket_1449, _start_1448, D, _ok_1457, _condition_1474, finch_size(G, 0), finch_size(G, 1))
        _ok_1457 = glam_release!(_ok_1457, glam_args)
        if _condition_1474[]
            _condition_1474 = glam_release!(_condition_1474, glam_args)
            _init_arg_1463 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_bucket_1449, _delta_1447, _init_arg_1463, _start_1448, D, G, ) = kernel_342dbc7da373433892151ab012163179(D, _D_bucket_1449, _delta_1447, _start_1448, G, _init_arg_1463)
            _D_reached_1462 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1463[]))), Int(_init_arg_1463[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1463[])), Finch.PlusOneVector(Int64[])))
            _init_arg_1463 = glam_release!(_init_arg_1463, glam_args)
            _bucket_1458 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_1459 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_1464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_1487 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_reached_1462, _bucket_1458, _condition_1464, _delta_1447, _init_arg_1487, _start_1448, D, G, ) = kernel_3c2a0ac082134a92ad9ae5a9d76f93a1(_D_bucket_1449, _D_reached_1462, _delta_1447, _start_1448, D, G, _bucket_1458, _remaining_1459, _condition_1464, _init_arg_1487)
            _D_bucket_1449 = glam_release!(_D_bucket_1449, glam_args)
            _remaining_1459 = glam_release!(_remaining_1459, glam_args)
            _active_1478 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1487[]))), Int(_init_arg_1487[])))
            _init_arg_1487 = glam_release!(_init_arg_1487, glam_args)
            __active_1478_nnz_count_1500 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_1478_nnz_count_1500 = glam_release!(__active_1478_nnz_count_1500, glam_args)
            _init_arg_1488 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_active_1478, _bucket_1458, _condition_1464, _delta_1447, _init_arg_1488, _start_1448, D, G, ) = kernel_e1cc3516e5ca43fdaee7389093843988(_D_reached_1462, _active_1478, _bucket_1458, _condition_1464, _delta_1447, _start_1448, D, G, _init_arg_1488)
            _D_reached_1462 = glam_release!(_D_reached_1462, glam_args)
            __D_reached_1462_new_1485 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1488[]))), Int(_init_arg_1488[])))
            _init_arg_1488 = glam_release!(_init_arg_1488, glam_args)
            ___D_reached_1462_new_1485_nnz_count_1510 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_1498 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_1462_new_1485, _bucket_1458, _condition_1464, _delta_1447, _init_arg_1498, _start_1448, D, G, ) = kernel_268e9c87099742cb9b6fd9bce0e2ab1e(_active_1478, __D_reached_1462_new_1485, _bucket_1458, _condition_1464, _delta_1447, _start_1448, D, G, _init_arg_1498)
            _active_1478 = glam_release!(_active_1478, glam_args)
            __active_1478_alt_1497 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1498[]))), Int(_init_arg_1498[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1498[])), Finch.PlusOneVector(Int64[])))
            _init_arg_1498 = glam_release!(_init_arg_1498, glam_args)
            _init_arg_1508 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_1462_new_1485, __active_1478_alt_1497, _bucket_1458, _condition_1464, _delta_1447, _init_arg_1508, _start_1448, D, G, ) = kernel_e0ded18460ee45bbbc7511c62c406aed(__D_reached_1462_new_1485, __active_1478_alt_1497, _bucket_1458, _condition_1464, _delta_1447, _start_1448, D, G, _init_arg_1508)
            ___D_reached_1462_new_1485_alt_1507 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1508[]))), Int(_init_arg_1508[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1508[])), Finch.PlusOneVector(Int64[])))
            _init_arg_1508 = glam_release!(_init_arg_1508, glam_args)
            _G_stored_1513 = glam_dimension_size(G, 1)
            _G_stored_1519 = glam_dimension_size(G, 1)
            while _condition_1464[]
                _condition_1464 = glam_release!(_condition_1464, glam_args)
                _lo_1460 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_1461 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_1478 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_1449_prev_1477 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_1486 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_1478_in_dense_1499 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_1462_new_1485_in_dense_1509 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_1478_nnz_count_1500 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_in_dense_1499, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _changed_1486, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, __active_1478_nnz_count_1500, ) = kernel_09527316196541a08025272eff449dd9(_start_1448, _bucket_1458, _delta_1447, D, ___D_reached_1462_new_1485_alt_1507, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, G, _lo_1460, _hi_1461, _active_1478, __D_bucket_1449_prev_1477, _changed_1486, __active_1478_in_dense_1499, ___D_reached_1462_new_1485_in_dense_1509, __active_1478_nnz_count_1500, finch_size(D, 0))
                while _changed_1486[]
                    _changed_1486 = glam_release!(_changed_1486, glam_args)
                    ___D_reached_1462_new_1485_in_dense_1509 = glam_release!(___D_reached_1462_new_1485_in_dense_1509, glam_args)
                    if __active_1478_in_dense_1499[]
                        __active_1478_in_dense_1499 = glam_release!(__active_1478_in_dense_1499, glam_args)
                        __active_1478_stored_1512 = glam_nnz(_active_1478, __active_1478_nnz_count_1500, 0)
                        ___D_reached_1462_new_1485_est_1514 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_1462_new_1485_use_dense_1511 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_use_dense_1511, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_ddf19b00e8f541ee880fc4ca699d0042(__active_1478_stored_1512, G, _G_stored_1513, __D_reached_1462_new_1485, ___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, __active_1478_alt_1497, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, ___D_reached_1462_new_1485_est_1514, ___D_reached_1462_new_1485_use_dense_1511)
                        ___D_reached_1462_new_1485_est_1514 = glam_release!(___D_reached_1462_new_1485_est_1514, glam_args)
                        __active_1478_stored_1512 = glam_release!(__active_1478_stored_1512, glam_args)
                        if ___D_reached_1462_new_1485_use_dense_1511[]
                            ___D_reached_1462_new_1485_nnz_count_1510 = glam_release!(___D_reached_1462_new_1485_nnz_count_1510, glam_args)
                            __D_reached_1462_new_1485 = glam_release!(__D_reached_1462_new_1485, glam_args)
                            __D_reached_1462_new_1485 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_1462_new_1485_nnz_count_1510 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ___D_reached_1462_new_1485_nnz_count_1510, ) = kernel_a0817cf7b3134edfbe6b40b504e2f6a9(_active_1478, G, ___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, __D_reached_1462_new_1485, ___D_reached_1462_new_1485_nnz_count_1510, finch_size(_active_1478, 0), finch_size(G, 1))
                            ___D_reached_1462_new_1485_use_dense_1511 = glam_release!(___D_reached_1462_new_1485_use_dense_1511, glam_args)
                            ___D_reached_1462_new_1485_stored_1515 = glam_nnz(__D_reached_1462_new_1485, ___D_reached_1462_new_1485_nnz_count_1510, 0)
                            ___D_reached_1462_new_1485_use_dense_1511 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_1462_new_1485_to_sparse_1516 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_to_sparse_1516, ___D_reached_1462_new_1485_use_dense_1511, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_6a11e82de5774a74bad220b1e2be8a98(___D_reached_1462_new_1485_stored_1515, __D_reached_1462_new_1485, ___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ___D_reached_1462_new_1485_use_dense_1511, ___D_reached_1462_new_1485_to_sparse_1516)
                            ___D_reached_1462_new_1485_stored_1515 = glam_release!(___D_reached_1462_new_1485_stored_1515, glam_args)
                            if ___D_reached_1462_new_1485_to_sparse_1516[]
                                ___D_reached_1462_new_1485_to_sparse_1516 = glam_release!(___D_reached_1462_new_1485_to_sparse_1516, glam_args)
                                ___D_reached_1462_new_1485_alt_1507 = glam_release!(___D_reached_1462_new_1485_alt_1507, glam_args)
                                ___D_reached_1462_new_1485_alt_1507 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1462_new_1485, 0), ))
                                (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_use_dense_1511, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_f6d23da9632f4e49be8b1c9354cb22e3(__D_reached_1462_new_1485, ___D_reached_1462_new_1485_use_dense_1511, __D_bucket_1449_prev_1477, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ___D_reached_1462_new_1485_alt_1507, finch_size(__D_reached_1462_new_1485, 0))
                            else
                                ___D_reached_1462_new_1485_to_sparse_1516 = glam_release!(___D_reached_1462_new_1485_to_sparse_1516, glam_args)
                            end
                        else
                            ___D_reached_1462_new_1485_alt_1507 = glam_release!(___D_reached_1462_new_1485_alt_1507, glam_args)
                            ___D_reached_1462_new_1485_alt_1507 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_use_dense_1511, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_aa874427640b4fb3b6d25047894c545f(_active_1478, G, ___D_reached_1462_new_1485_use_dense_1511, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, ___D_reached_1462_new_1485_alt_1507, finch_size(_active_1478, 0), finch_size(G, 1))
                        end
                        ___D_reached_1462_new_1485_in_dense_1509 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_53ebb0ba3f1e4449a4ecab85b5697d68(___D_reached_1462_new_1485_use_dense_1511, ___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ___D_reached_1462_new_1485_in_dense_1509)
                        ___D_reached_1462_new_1485_use_dense_1511 = glam_release!(___D_reached_1462_new_1485_use_dense_1511, glam_args)
                    else
                        __active_1478_in_dense_1499 = glam_release!(__active_1478_in_dense_1499, glam_args)
                        ___active_1478_alt_1497_stored_1518 = glam_dimension_size(__active_1478_alt_1497, 0)
                        ___D_reached_1462_new_1485_est_1520 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_1462_new_1485_use_dense_1517 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_use_dense_1517, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_5af5b0550aae4bdd9999cc2bc0214b22(___active_1478_alt_1497_stored_1518, G, _G_stored_1519, __D_reached_1462_new_1485, ___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, __active_1478_alt_1497, _G_stored_1513, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, ___D_reached_1462_new_1485_est_1520, ___D_reached_1462_new_1485_use_dense_1517)
                        ___D_reached_1462_new_1485_est_1520 = glam_release!(___D_reached_1462_new_1485_est_1520, glam_args)
                        ___active_1478_alt_1497_stored_1518 = glam_release!(___active_1478_alt_1497_stored_1518, glam_args)
                        if ___D_reached_1462_new_1485_use_dense_1517[]
                            ___D_reached_1462_new_1485_nnz_count_1510 = glam_release!(___D_reached_1462_new_1485_nnz_count_1510, glam_args)
                            __D_reached_1462_new_1485 = glam_release!(__D_reached_1462_new_1485, glam_args)
                            __D_reached_1462_new_1485 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_1462_new_1485_nnz_count_1510 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ___D_reached_1462_new_1485_nnz_count_1510, ) = kernel_7625b889b9164814879a86624b82bf20(__active_1478_alt_1497, G, ___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, __D_reached_1462_new_1485, ___D_reached_1462_new_1485_nnz_count_1510, finch_size(__active_1478_alt_1497, 0), finch_size(G, 1))
                            ___D_reached_1462_new_1485_use_dense_1517 = glam_release!(___D_reached_1462_new_1485_use_dense_1517, glam_args)
                            ___D_reached_1462_new_1485_stored_1521 = glam_nnz(__D_reached_1462_new_1485, ___D_reached_1462_new_1485_nnz_count_1510, 0)
                            ___D_reached_1462_new_1485_use_dense_1517 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_1462_new_1485_to_sparse_1522 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_to_sparse_1522, ___D_reached_1462_new_1485_use_dense_1517, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_6a11e82de5774a74bad220b1e2be8a98(___D_reached_1462_new_1485_stored_1521, __D_reached_1462_new_1485, ___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ___D_reached_1462_new_1485_use_dense_1517, ___D_reached_1462_new_1485_to_sparse_1522)
                            ___D_reached_1462_new_1485_stored_1521 = glam_release!(___D_reached_1462_new_1485_stored_1521, glam_args)
                            if ___D_reached_1462_new_1485_to_sparse_1522[]
                                ___D_reached_1462_new_1485_to_sparse_1522 = glam_release!(___D_reached_1462_new_1485_to_sparse_1522, glam_args)
                                ___D_reached_1462_new_1485_alt_1507 = glam_release!(___D_reached_1462_new_1485_alt_1507, glam_args)
                                ___D_reached_1462_new_1485_alt_1507 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1462_new_1485, 0), ))
                                (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_use_dense_1517, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_f6d23da9632f4e49be8b1c9354cb22e3(__D_reached_1462_new_1485, ___D_reached_1462_new_1485_use_dense_1517, __D_bucket_1449_prev_1477, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ___D_reached_1462_new_1485_alt_1507, finch_size(__D_reached_1462_new_1485, 0))
                            else
                                ___D_reached_1462_new_1485_to_sparse_1522 = glam_release!(___D_reached_1462_new_1485_to_sparse_1522, glam_args)
                            end
                        else
                            ___D_reached_1462_new_1485_alt_1507 = glam_release!(___D_reached_1462_new_1485_alt_1507, glam_args)
                            ___D_reached_1462_new_1485_alt_1507 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_use_dense_1517, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_485d92d872b547728e043f25095bd6bd(__active_1478_alt_1497, G, ___D_reached_1462_new_1485_use_dense_1517, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, ___D_reached_1462_new_1485_alt_1507, finch_size(__active_1478_alt_1497, 0), finch_size(G, 1))
                        end
                        ___D_reached_1462_new_1485_in_dense_1509 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_53ebb0ba3f1e4449a4ecab85b5697d68(___D_reached_1462_new_1485_use_dense_1517, ___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ___D_reached_1462_new_1485_in_dense_1509)
                        ___D_reached_1462_new_1485_use_dense_1517 = glam_release!(___D_reached_1462_new_1485_use_dense_1517, glam_args)
                    end
                    if ___D_reached_1462_new_1485_in_dense_1509[]
                        (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_af6f7176f5bc4c6a83b1d77a0d1b4366(D, __D_reached_1462_new_1485, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, G, finch_size(D, 0))
                        ___D_reached_1462_new_1485_stored_1502 = glam_nnz(__D_reached_1462_new_1485, ___D_reached_1462_new_1485_nnz_count_1510, 0)
                        __active_1478_est_1503 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_1478_use_dense_1501 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_5675342a0a57455a8d542f95795315eb(___D_reached_1462_new_1485_stored_1502, _active_1478, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, __active_1478_est_1503, __active_1478_use_dense_1501)
                        ___D_reached_1462_new_1485_stored_1502 = glam_release!(___D_reached_1462_new_1485_stored_1502, glam_args)
                        __active_1478_est_1503 = glam_release!(__active_1478_est_1503, glam_args)
                        if __active_1478_use_dense_1501[]
                            __active_1478_nnz_count_1500 = glam_release!(__active_1478_nnz_count_1500, glam_args)
                            _active_1478 = glam_release!(_active_1478, glam_args)
                            _active_1478 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_1462_new_1485, 0), ))
                            __active_1478_nnz_count_1500 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, __active_1478_nnz_count_1500, ) = kernel_07169a4a47f64c1cbdce97f099e57c26(__D_reached_1462_new_1485, __D_bucket_1449_prev_1477, D, _lo_1460, _hi_1461, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _start_1448, G, _active_1478, __active_1478_nnz_count_1500, finch_size(__D_reached_1462_new_1485, 0))
                            __active_1478_use_dense_1501 = glam_release!(__active_1478_use_dense_1501, glam_args)
                            __active_1478_stored_1504 = glam_nnz(_active_1478, __active_1478_nnz_count_1500, 0)
                            __active_1478_use_dense_1501 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_1478_to_sparse_1505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_to_sparse_1505, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_c6d6a7d6c1b644fba3c205f7550dcb24(__active_1478_stored_1504, _active_1478, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, __active_1478_use_dense_1501, __active_1478_to_sparse_1505)
                            __active_1478_stored_1504 = glam_release!(__active_1478_stored_1504, glam_args)
                            if __active_1478_to_sparse_1505[]
                                __active_1478_to_sparse_1505 = glam_release!(__active_1478_to_sparse_1505, glam_args)
                                __active_1478_alt_1497 = glam_release!(__active_1478_alt_1497, glam_args)
                                __active_1478_alt_1497 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1478, 0), ))
                                (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_7c1f84c096934f54ae39d3ac81ae0f1a(_active_1478, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, __active_1478_alt_1497, finch_size(_active_1478, 0))
                            else
                                __active_1478_to_sparse_1505 = glam_release!(__active_1478_to_sparse_1505, glam_args)
                            end
                        else
                            __active_1478_alt_1497 = glam_release!(__active_1478_alt_1497, glam_args)
                            __active_1478_alt_1497 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1462_new_1485, 0), ))
                            (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_a39f7b3d9e5d42ba80d681a4b7166a71(__D_reached_1462_new_1485, __D_bucket_1449_prev_1477, D, _lo_1460, _hi_1461, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _start_1448, G, __active_1478_alt_1497, finch_size(__D_reached_1462_new_1485, 0))
                        end
                    else
                        (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_a17482c364b64e36be560eac0903fde8(D, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, G, finch_size(D, 0))
                        ___D_reached_1462_new_1485_stored_1502 = glam_dimension_size(___D_reached_1462_new_1485_alt_1507, 0)
                        __active_1478_est_1503 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_1478_use_dense_1501 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_5675342a0a57455a8d542f95795315eb(___D_reached_1462_new_1485_stored_1502, _active_1478, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, __active_1478_est_1503, __active_1478_use_dense_1501)
                        ___D_reached_1462_new_1485_stored_1502 = glam_release!(___D_reached_1462_new_1485_stored_1502, glam_args)
                        __active_1478_est_1503 = glam_release!(__active_1478_est_1503, glam_args)
                        if __active_1478_use_dense_1501[]
                            __active_1478_nnz_count_1500 = glam_release!(__active_1478_nnz_count_1500, glam_args)
                            _active_1478 = glam_release!(_active_1478, glam_args)
                            _active_1478 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_1462_new_1485_alt_1507, 0), ))
                            __active_1478_nnz_count_1500 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, __active_1478_nnz_count_1500, ) = kernel_1b7a62f942844912ad66a0211a899aa2(___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, D, _lo_1460, _hi_1461, ___D_reached_1462_new_1485_in_dense_1509, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _start_1448, G, _active_1478, __active_1478_nnz_count_1500, finch_size(___D_reached_1462_new_1485_alt_1507, 0))
                            __active_1478_use_dense_1501 = glam_release!(__active_1478_use_dense_1501, glam_args)
                            __active_1478_stored_1504 = glam_nnz(_active_1478, __active_1478_nnz_count_1500, 0)
                            __active_1478_use_dense_1501 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_1478_to_sparse_1505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_to_sparse_1505, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_c6d6a7d6c1b644fba3c205f7550dcb24(__active_1478_stored_1504, _active_1478, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, __active_1478_use_dense_1501, __active_1478_to_sparse_1505)
                            __active_1478_stored_1504 = glam_release!(__active_1478_stored_1504, glam_args)
                            if __active_1478_to_sparse_1505[]
                                __active_1478_to_sparse_1505 = glam_release!(__active_1478_to_sparse_1505, glam_args)
                                __active_1478_alt_1497 = glam_release!(__active_1478_alt_1497, glam_args)
                                __active_1478_alt_1497 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1478, 0), ))
                                (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_7c1f84c096934f54ae39d3ac81ae0f1a(_active_1478, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, __active_1478_alt_1497, finch_size(_active_1478, 0))
                            else
                                __active_1478_to_sparse_1505 = glam_release!(__active_1478_to_sparse_1505, glam_args)
                            end
                        else
                            __active_1478_alt_1497 = glam_release!(__active_1478_alt_1497, glam_args)
                            __active_1478_alt_1497 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_1462_new_1485_alt_1507, 0), ))
                            (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_50dcda1593734fa7ab90a15b5542930c(___D_reached_1462_new_1485_alt_1507, __D_bucket_1449_prev_1477, D, _lo_1460, _hi_1461, ___D_reached_1462_new_1485_in_dense_1509, __D_reached_1462_new_1485, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _start_1448, G, __active_1478_alt_1497, finch_size(___D_reached_1462_new_1485_alt_1507, 0))
                        end
                    end
                    __active_1478_in_dense_1499 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_in_dense_1499, __active_1478_use_dense_1501, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_9b99e53121a14913a075ae0b08fdc3c4(__active_1478_use_dense_1501, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, __active_1478_in_dense_1499)
                    if __active_1478_use_dense_1501[]
                        __active_1478_use_dense_1501 = glam_release!(__active_1478_use_dense_1501, glam_args)
                        _changed_1486 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_in_dense_1499, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _changed_1486, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_cb68f371580a4d39b4b6741e7136babc(_active_1478, D, _lo_1460, _hi_1461, __D_bucket_1449_prev_1477, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_in_dense_1499, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _start_1448, G, _changed_1486, finch_size(_active_1478, 0))
                    else
                        __active_1478_use_dense_1501 = glam_release!(__active_1478_use_dense_1501, glam_args)
                        _changed_1486 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_bucket_1449_prev_1477, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_in_dense_1499, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _changed_1486, _delta_1447, _hi_1461, _lo_1460, _start_1448, D, G, ) = kernel_108cc6d00b9b428689f97901183c3938(__active_1478_alt_1497, D, _lo_1460, _hi_1461, __D_bucket_1449_prev_1477, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_reached_1462_new_1485, __active_1478_in_dense_1499, _G_stored_1513, _G_stored_1519, _active_1478, _bucket_1458, _delta_1447, _start_1448, G, _changed_1486, finch_size(__active_1478_alt_1497, 0))
                    end
                end
                _changed_1486 = glam_release!(_changed_1486, glam_args)
                __active_1478_in_alt_1506 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_reached_1462_new_1485, __active_1478_alt_1497, __active_1478_in_alt_1506, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _start_1448, D, G, ) = kernel_2ff4d91fe7804361aafb57fa294c55f6(__active_1478_in_dense_1499, ___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_dense_1509, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _start_1448, D, G, __active_1478_in_alt_1506)
                __D_bucket_1449_prev_1477 = glam_release!(__D_bucket_1449_prev_1477, glam_args)
                __active_1478_in_dense_1499 = glam_release!(__active_1478_in_dense_1499, glam_args)
                __active_1478_nnz_count_1500 = glam_release!(__active_1478_nnz_count_1500, glam_args)
                _active_1478 = glam_release!(_active_1478, glam_args)
                _hi_1461 = glam_release!(_hi_1461, glam_args)
                _lo_1460 = glam_release!(_lo_1460, glam_args)
                if __active_1478_in_alt_1506[]
                    __active_1478_in_alt_1506 = glam_release!(__active_1478_in_alt_1506, glam_args)
                else
                    __active_1478_in_alt_1506 = glam_release!(__active_1478_in_alt_1506, glam_args)
                end
                ___D_reached_1462_new_1485_in_alt_1523 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_1462_new_1485_alt_1507, ___D_reached_1462_new_1485_in_alt_1523, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _start_1448, D, G, ) = kernel_708ea463aee14b48b35221bdf12b32f9(___D_reached_1462_new_1485_in_dense_1509, ___D_reached_1462_new_1485_alt_1507, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _start_1448, D, G, ___D_reached_1462_new_1485_in_alt_1523)
                ___D_reached_1462_new_1485_in_dense_1509 = glam_release!(___D_reached_1462_new_1485_in_dense_1509, glam_args)
                if ___D_reached_1462_new_1485_in_alt_1523[]
                    ___D_reached_1462_new_1485_in_alt_1523 = glam_release!(___D_reached_1462_new_1485_in_alt_1523, glam_args)
                    ___D_reached_1462_new_1485_nnz_count_1510 = glam_release!(___D_reached_1462_new_1485_nnz_count_1510, glam_args)
                    __D_reached_1462_new_1485 = glam_release!(__D_reached_1462_new_1485, glam_args)
                    __D_reached_1462_new_1485 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_1462_new_1485_alt_1507, 0), ))
                    ___D_reached_1462_new_1485_nnz_count_1510 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (___D_reached_1462_new_1485_alt_1507, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _start_1448, D, G, ___D_reached_1462_new_1485_nnz_count_1510, ) = kernel_607e8aafab8c45e2a97cbb4cd6f00f41(___D_reached_1462_new_1485_alt_1507, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _delta_1447, _start_1448, D, G, __D_reached_1462_new_1485, ___D_reached_1462_new_1485_nnz_count_1510, finch_size(___D_reached_1462_new_1485_alt_1507, 0))
                else
                    ___D_reached_1462_new_1485_in_alt_1523 = glam_release!(___D_reached_1462_new_1485_in_alt_1523, glam_args)
                end
                _remaining_1459 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_1464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_1462_new_1485_alt_1507, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, _bucket_1458, _condition_1464, _delta_1447, _start_1448, D, G, ) = kernel_607ac63eb1a0461c8c3352a4d1caacdd(_bucket_1458, D, _start_1448, _delta_1447, ___D_reached_1462_new_1485_alt_1507, __D_reached_1462_new_1485, __active_1478_alt_1497, _G_stored_1513, _G_stored_1519, G, _remaining_1459, _condition_1464, finch_size(D, 0))
                _remaining_1459 = glam_release!(_remaining_1459, glam_args)
            end
            _condition_1464 = glam_release!(_condition_1464, glam_args)
            ___D_reached_1462_new_1485_alt_1507 = glam_release!(___D_reached_1462_new_1485_alt_1507, glam_args)
            ___D_reached_1462_new_1485_nnz_count_1510 = glam_release!(___D_reached_1462_new_1485_nnz_count_1510, glam_args)
            __D_reached_1462_new_1485 = glam_release!(__D_reached_1462_new_1485, glam_args)
            __active_1478_alt_1497 = glam_release!(__active_1478_alt_1497, glam_args)
            _G_stored_1513 = glam_release!(_G_stored_1513, glam_args)
            _G_stored_1519 = glam_release!(_G_stored_1519, glam_args)
            _bucket_1458 = glam_release!(_bucket_1458, glam_args)
            _delta_1447 = glam_release!(_delta_1447, glam_args)
            _start_1448 = glam_release!(_start_1448, glam_args)
        else
            _condition_1474 = glam_release!(_condition_1474, glam_args)
            _G_L_1451 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_1454 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _init_arg_1470 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_bucket_1449, _G_H_1454, _G_L_1451, _delta_1447, _init_arg_1470, _start_1448, D, ) = kernel_70889fc3df374756b845dc9a9865721f(_delta_1447, G, D, _D_bucket_1449, _start_1448, _G_L_1451, _G_H_1454, _init_arg_1470, finch_size(G, 0), finch_size(G, 1))
            _D_reached_1469 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1470[]))), Int(_init_arg_1470[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1470[])), Finch.PlusOneVector(Int64[])))
            _init_arg_1470 = glam_release!(_init_arg_1470, glam_args)
            _bucket_1465 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_1466 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_1473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_1491 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_reached_1469, _G_H_1454, _G_L_1451, _bucket_1465, _condition_1473, _delta_1447, _init_arg_1491, _start_1448, D, ) = kernel_9e2e1337b161403f86167c7c433b3c3d(_D_bucket_1449, _D_reached_1469, _G_H_1454, _G_L_1451, _delta_1447, _start_1448, D, _bucket_1465, _remaining_1466, _condition_1473, _init_arg_1491)
            _D_bucket_1449 = glam_release!(_D_bucket_1449, glam_args)
            _remaining_1466 = glam_release!(_remaining_1466, glam_args)
            _active_1480 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1491[]))), Int(_init_arg_1491[])))
            _init_arg_1491 = glam_release!(_init_arg_1491, glam_args)
            __active_1480_nnz_count_1527 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_1480_nnz_count_1527 = glam_release!(__active_1480_nnz_count_1527, glam_args)
            _init_arg_1492 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _condition_1473, _delta_1447, _init_arg_1492, _start_1448, D, ) = kernel_5a6967b2e5ea46e5b611a95da95e4932(_D_reached_1469, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _condition_1473, _delta_1447, _start_1448, D, _init_arg_1492)
            _D_reached_1469 = glam_release!(_D_reached_1469, glam_args)
            __D_reached_1469_new_1489 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1492[]))), Int(_init_arg_1492[])))
            _init_arg_1492 = glam_release!(_init_arg_1492, glam_args)
            ___D_reached_1469_new_1489_nnz_count_1537 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_1525 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_1469_new_1489, _G_H_1454, _G_L_1451, _bucket_1465, _condition_1473, _delta_1447, _init_arg_1525, _start_1448, D, ) = kernel_674f3c6386b74426b100759f963aa5c7(_active_1480, __D_reached_1469_new_1489, _G_H_1454, _G_L_1451, _bucket_1465, _condition_1473, _delta_1447, _start_1448, D, _init_arg_1525)
            _active_1480 = glam_release!(_active_1480, glam_args)
            __active_1480_alt_1524 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1525[]))), Int(_init_arg_1525[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1525[])), Finch.PlusOneVector(Int64[])))
            _init_arg_1525 = glam_release!(_init_arg_1525, glam_args)
            _init_arg_1535 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_1469_new_1489, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _condition_1473, _delta_1447, _init_arg_1535, _start_1448, D, ) = kernel_0269c15c37af47c8b7af54af71cf7f6c(__D_reached_1469_new_1489, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _condition_1473, _delta_1447, _start_1448, D, _init_arg_1535)
            ___D_reached_1469_new_1489_alt_1534 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1535[]))), Int(_init_arg_1535[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1535[])), Finch.PlusOneVector(Int64[])))
            _init_arg_1535 = glam_release!(_init_arg_1535, glam_args)
            __G_L_1451_stored_1540 = glam_dimension_size(_G_L_1451, 1)
            __G_L_1451_stored_1546 = glam_dimension_size(_G_L_1451, 1)
            while _condition_1473[]
                _condition_1473 = glam_release!(_condition_1473, glam_args)
                _lo_1467 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_1468 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_1480 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_1449_prev_1479 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_1490 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_1480_in_dense_1526 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_1469_new_1489_in_dense_1536 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_1480_nnz_count_1527 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_in_dense_1526, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _changed_1490, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __active_1480_nnz_count_1527, ) = kernel_29a0cad9f2da4da68ecfdfb98861e465(_start_1448, _bucket_1465, _delta_1447, D, ___D_reached_1469_new_1489_alt_1534, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _lo_1467, _hi_1468, _active_1480, __D_bucket_1449_prev_1479, _changed_1490, __active_1480_in_dense_1526, ___D_reached_1469_new_1489_in_dense_1536, __active_1480_nnz_count_1527, finch_size(D, 0))
                while _changed_1490[]
                    _changed_1490 = glam_release!(_changed_1490, glam_args)
                    ___D_reached_1469_new_1489_in_dense_1536 = glam_release!(___D_reached_1469_new_1489_in_dense_1536, glam_args)
                    if __active_1480_in_dense_1526[]
                        __active_1480_in_dense_1526 = glam_release!(__active_1480_in_dense_1526, glam_args)
                        __active_1480_stored_1539 = glam_nnz(_active_1480, __active_1480_nnz_count_1527, 0)
                        ___D_reached_1469_new_1489_est_1541 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_1469_new_1489_use_dense_1538 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_use_dense_1538, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_8fbda9b31d344f09aa319479d755c047(__active_1480_stored_1539, _G_L_1451, __G_L_1451_stored_1540, __D_reached_1469_new_1489, ___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_est_1541, ___D_reached_1469_new_1489_use_dense_1538)
                        ___D_reached_1469_new_1489_est_1541 = glam_release!(___D_reached_1469_new_1489_est_1541, glam_args)
                        __active_1480_stored_1539 = glam_release!(__active_1480_stored_1539, glam_args)
                        if ___D_reached_1469_new_1489_use_dense_1538[]
                            ___D_reached_1469_new_1489_nnz_count_1537 = glam_release!(___D_reached_1469_new_1489_nnz_count_1537, glam_args)
                            __D_reached_1469_new_1489 = glam_release!(__D_reached_1469_new_1489, glam_args)
                            __D_reached_1469_new_1489 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_1451, 1), ))
                            ___D_reached_1469_new_1489_nnz_count_1537 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_nnz_count_1537, ) = kernel_9bf60a1deb8146b3825b27ad038a8ccf(_active_1480, _G_L_1451, ___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __D_reached_1469_new_1489, ___D_reached_1469_new_1489_nnz_count_1537, finch_size(_active_1480, 0), finch_size(_G_L_1451, 1))
                            ___D_reached_1469_new_1489_use_dense_1538 = glam_release!(___D_reached_1469_new_1489_use_dense_1538, glam_args)
                            ___D_reached_1469_new_1489_stored_1542 = glam_nnz(__D_reached_1469_new_1489, ___D_reached_1469_new_1489_nnz_count_1537, 0)
                            ___D_reached_1469_new_1489_use_dense_1538 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_1469_new_1489_to_sparse_1543 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_to_sparse_1543, ___D_reached_1469_new_1489_use_dense_1538, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_d9dcd7db2a964cbc87fe54bf6aff617c(___D_reached_1469_new_1489_stored_1542, __D_reached_1469_new_1489, ___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_use_dense_1538, ___D_reached_1469_new_1489_to_sparse_1543)
                            ___D_reached_1469_new_1489_stored_1542 = glam_release!(___D_reached_1469_new_1489_stored_1542, glam_args)
                            if ___D_reached_1469_new_1489_to_sparse_1543[]
                                ___D_reached_1469_new_1489_to_sparse_1543 = glam_release!(___D_reached_1469_new_1489_to_sparse_1543, glam_args)
                                ___D_reached_1469_new_1489_alt_1534 = glam_release!(___D_reached_1469_new_1489_alt_1534, glam_args)
                                ___D_reached_1469_new_1489_alt_1534 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1469_new_1489, 0), ))
                                (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_use_dense_1538, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_b70399e066094db78f9a9bedacd4cbae(__D_reached_1469_new_1489, ___D_reached_1469_new_1489_use_dense_1538, __D_bucket_1449_prev_1479, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_alt_1534, finch_size(__D_reached_1469_new_1489, 0))
                            else
                                ___D_reached_1469_new_1489_to_sparse_1543 = glam_release!(___D_reached_1469_new_1489_to_sparse_1543, glam_args)
                            end
                        else
                            ___D_reached_1469_new_1489_alt_1534 = glam_release!(___D_reached_1469_new_1489_alt_1534, glam_args)
                            ___D_reached_1469_new_1489_alt_1534 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_1451, 1), ))
                            (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_use_dense_1538, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_eb14c765a0ee4ffd931243567efb3597(_active_1480, _G_L_1451, ___D_reached_1469_new_1489_use_dense_1538, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_alt_1534, finch_size(_active_1480, 0), finch_size(_G_L_1451, 1))
                        end
                        ___D_reached_1469_new_1489_in_dense_1536 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_765f223cd9284b11a1466c6affb9a1f2(___D_reached_1469_new_1489_use_dense_1538, ___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_in_dense_1536)
                        ___D_reached_1469_new_1489_use_dense_1538 = glam_release!(___D_reached_1469_new_1489_use_dense_1538, glam_args)
                    else
                        __active_1480_in_dense_1526 = glam_release!(__active_1480_in_dense_1526, glam_args)
                        ___active_1480_alt_1524_stored_1545 = glam_dimension_size(__active_1480_alt_1524, 0)
                        ___D_reached_1469_new_1489_est_1547 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_1469_new_1489_use_dense_1544 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_use_dense_1544, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_fbf1fb8defa843818d6df99321db36ad(___active_1480_alt_1524_stored_1545, _G_L_1451, __G_L_1451_stored_1546, __D_reached_1469_new_1489, ___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, __G_L_1451_stored_1540, __active_1480_alt_1524, _G_H_1454, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_est_1547, ___D_reached_1469_new_1489_use_dense_1544)
                        ___D_reached_1469_new_1489_est_1547 = glam_release!(___D_reached_1469_new_1489_est_1547, glam_args)
                        ___active_1480_alt_1524_stored_1545 = glam_release!(___active_1480_alt_1524_stored_1545, glam_args)
                        if ___D_reached_1469_new_1489_use_dense_1544[]
                            ___D_reached_1469_new_1489_nnz_count_1537 = glam_release!(___D_reached_1469_new_1489_nnz_count_1537, glam_args)
                            __D_reached_1469_new_1489 = glam_release!(__D_reached_1469_new_1489, glam_args)
                            __D_reached_1469_new_1489 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_1451, 1), ))
                            ___D_reached_1469_new_1489_nnz_count_1537 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_nnz_count_1537, ) = kernel_0f3ff410795049689288cfda96a51183(__active_1480_alt_1524, _G_L_1451, ___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, __G_L_1451_stored_1540, __G_L_1451_stored_1546, _G_H_1454, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __D_reached_1469_new_1489, ___D_reached_1469_new_1489_nnz_count_1537, finch_size(__active_1480_alt_1524, 0), finch_size(_G_L_1451, 1))
                            ___D_reached_1469_new_1489_use_dense_1544 = glam_release!(___D_reached_1469_new_1489_use_dense_1544, glam_args)
                            ___D_reached_1469_new_1489_stored_1548 = glam_nnz(__D_reached_1469_new_1489, ___D_reached_1469_new_1489_nnz_count_1537, 0)
                            ___D_reached_1469_new_1489_use_dense_1544 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_1469_new_1489_to_sparse_1549 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_to_sparse_1549, ___D_reached_1469_new_1489_use_dense_1544, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_d9dcd7db2a964cbc87fe54bf6aff617c(___D_reached_1469_new_1489_stored_1548, __D_reached_1469_new_1489, ___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_use_dense_1544, ___D_reached_1469_new_1489_to_sparse_1549)
                            ___D_reached_1469_new_1489_stored_1548 = glam_release!(___D_reached_1469_new_1489_stored_1548, glam_args)
                            if ___D_reached_1469_new_1489_to_sparse_1549[]
                                ___D_reached_1469_new_1489_to_sparse_1549 = glam_release!(___D_reached_1469_new_1489_to_sparse_1549, glam_args)
                                ___D_reached_1469_new_1489_alt_1534 = glam_release!(___D_reached_1469_new_1489_alt_1534, glam_args)
                                ___D_reached_1469_new_1489_alt_1534 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1469_new_1489, 0), ))
                                (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_use_dense_1544, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_b70399e066094db78f9a9bedacd4cbae(__D_reached_1469_new_1489, ___D_reached_1469_new_1489_use_dense_1544, __D_bucket_1449_prev_1479, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_alt_1534, finch_size(__D_reached_1469_new_1489, 0))
                            else
                                ___D_reached_1469_new_1489_to_sparse_1549 = glam_release!(___D_reached_1469_new_1489_to_sparse_1549, glam_args)
                            end
                        else
                            ___D_reached_1469_new_1489_alt_1534 = glam_release!(___D_reached_1469_new_1489_alt_1534, glam_args)
                            ___D_reached_1469_new_1489_alt_1534 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_1451, 1), ))
                            (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_use_dense_1544, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_19002ab77fd94d87a6f9bda8fb7e992f(__active_1480_alt_1524, _G_L_1451, ___D_reached_1469_new_1489_use_dense_1544, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, _G_H_1454, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_alt_1534, finch_size(__active_1480_alt_1524, 0), finch_size(_G_L_1451, 1))
                        end
                        ___D_reached_1469_new_1489_in_dense_1536 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_765f223cd9284b11a1466c6affb9a1f2(___D_reached_1469_new_1489_use_dense_1544, ___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_in_dense_1536)
                        ___D_reached_1469_new_1489_use_dense_1544 = glam_release!(___D_reached_1469_new_1489_use_dense_1544, glam_args)
                    end
                    if ___D_reached_1469_new_1489_in_dense_1536[]
                        (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_8cea1295e8d04416900060e9f704e5c7(D, __D_reached_1469_new_1489, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, finch_size(D, 0))
                        ___D_reached_1469_new_1489_stored_1529 = glam_nnz(__D_reached_1469_new_1489, ___D_reached_1469_new_1489_nnz_count_1537, 0)
                        __active_1480_est_1530 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_1480_use_dense_1528 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_78eb19309a6f4440ac33066d773e45db(___D_reached_1469_new_1489_stored_1529, _active_1480, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __active_1480_est_1530, __active_1480_use_dense_1528)
                        ___D_reached_1469_new_1489_stored_1529 = glam_release!(___D_reached_1469_new_1489_stored_1529, glam_args)
                        __active_1480_est_1530 = glam_release!(__active_1480_est_1530, glam_args)
                        if __active_1480_use_dense_1528[]
                            __active_1480_nnz_count_1527 = glam_release!(__active_1480_nnz_count_1527, glam_args)
                            _active_1480 = glam_release!(_active_1480, glam_args)
                            _active_1480 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_1469_new_1489, 0), ))
                            __active_1480_nnz_count_1527 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __active_1480_nnz_count_1527, ) = kernel_54c3d553903745618f00b99ec5eb50a0(__D_reached_1469_new_1489, __D_bucket_1449_prev_1479, D, _lo_1467, _hi_1468, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _start_1448, _active_1480, __active_1480_nnz_count_1527, finch_size(__D_reached_1469_new_1489, 0))
                            __active_1480_use_dense_1528 = glam_release!(__active_1480_use_dense_1528, glam_args)
                            __active_1480_stored_1531 = glam_nnz(_active_1480, __active_1480_nnz_count_1527, 0)
                            __active_1480_use_dense_1528 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_1480_to_sparse_1532 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_to_sparse_1532, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_97879cb6fe6b4d22afcbaf248840fb32(__active_1480_stored_1531, _active_1480, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __active_1480_use_dense_1528, __active_1480_to_sparse_1532)
                            __active_1480_stored_1531 = glam_release!(__active_1480_stored_1531, glam_args)
                            if __active_1480_to_sparse_1532[]
                                __active_1480_to_sparse_1532 = glam_release!(__active_1480_to_sparse_1532, glam_args)
                                __active_1480_alt_1524 = glam_release!(__active_1480_alt_1524, glam_args)
                                __active_1480_alt_1524 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1480, 0), ))
                                (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_6fa4631a7c2047c39348b32b6f4c2ac7(_active_1480, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __active_1480_alt_1524, finch_size(_active_1480, 0))
                            else
                                __active_1480_to_sparse_1532 = glam_release!(__active_1480_to_sparse_1532, glam_args)
                            end
                        else
                            __active_1480_alt_1524 = glam_release!(__active_1480_alt_1524, glam_args)
                            __active_1480_alt_1524 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1469_new_1489, 0), ))
                            (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_2ee64d94d0f74b69bd78a7554d5576bf(__D_reached_1469_new_1489, __D_bucket_1449_prev_1479, D, _lo_1467, _hi_1468, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _start_1448, __active_1480_alt_1524, finch_size(__D_reached_1469_new_1489, 0))
                        end
                    else
                        (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_9c76903e5ac64377aee7407b6dae6100(D, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, finch_size(D, 0))
                        ___D_reached_1469_new_1489_stored_1529 = glam_dimension_size(___D_reached_1469_new_1489_alt_1534, 0)
                        __active_1480_est_1530 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_1480_use_dense_1528 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_78eb19309a6f4440ac33066d773e45db(___D_reached_1469_new_1489_stored_1529, _active_1480, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __active_1480_est_1530, __active_1480_use_dense_1528)
                        ___D_reached_1469_new_1489_stored_1529 = glam_release!(___D_reached_1469_new_1489_stored_1529, glam_args)
                        __active_1480_est_1530 = glam_release!(__active_1480_est_1530, glam_args)
                        if __active_1480_use_dense_1528[]
                            __active_1480_nnz_count_1527 = glam_release!(__active_1480_nnz_count_1527, glam_args)
                            _active_1480 = glam_release!(_active_1480, glam_args)
                            _active_1480 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_1469_new_1489_alt_1534, 0), ))
                            __active_1480_nnz_count_1527 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __active_1480_nnz_count_1527, ) = kernel_c2e4440bca0f49d7b320eef109aebb61(___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, D, _lo_1467, _hi_1468, ___D_reached_1469_new_1489_in_dense_1536, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _start_1448, _active_1480, __active_1480_nnz_count_1527, finch_size(___D_reached_1469_new_1489_alt_1534, 0))
                            __active_1480_use_dense_1528 = glam_release!(__active_1480_use_dense_1528, glam_args)
                            __active_1480_stored_1531 = glam_nnz(_active_1480, __active_1480_nnz_count_1527, 0)
                            __active_1480_use_dense_1528 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_1480_to_sparse_1532 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_to_sparse_1532, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_97879cb6fe6b4d22afcbaf248840fb32(__active_1480_stored_1531, _active_1480, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __active_1480_use_dense_1528, __active_1480_to_sparse_1532)
                            __active_1480_stored_1531 = glam_release!(__active_1480_stored_1531, glam_args)
                            if __active_1480_to_sparse_1532[]
                                __active_1480_to_sparse_1532 = glam_release!(__active_1480_to_sparse_1532, glam_args)
                                __active_1480_alt_1524 = glam_release!(__active_1480_alt_1524, glam_args)
                                __active_1480_alt_1524 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1480, 0), ))
                                (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_6fa4631a7c2047c39348b32b6f4c2ac7(_active_1480, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __active_1480_alt_1524, finch_size(_active_1480, 0))
                            else
                                __active_1480_to_sparse_1532 = glam_release!(__active_1480_to_sparse_1532, glam_args)
                            end
                        else
                            __active_1480_alt_1524 = glam_release!(__active_1480_alt_1524, glam_args)
                            __active_1480_alt_1524 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_1469_new_1489_alt_1534, 0), ))
                            (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_85b7612160324bd6843388ed019cd4e2(___D_reached_1469_new_1489_alt_1534, __D_bucket_1449_prev_1479, D, _lo_1467, _hi_1468, ___D_reached_1469_new_1489_in_dense_1536, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _start_1448, __active_1480_alt_1524, finch_size(___D_reached_1469_new_1489_alt_1534, 0))
                        end
                    end
                    __active_1480_in_dense_1526 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_in_dense_1526, __active_1480_use_dense_1528, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_bb1345b818294439a756b8b237e6b748(__active_1480_use_dense_1528, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __active_1480_in_dense_1526)
                    if __active_1480_use_dense_1528[]
                        __active_1480_use_dense_1528 = glam_release!(__active_1480_use_dense_1528, glam_args)
                        _changed_1490 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_in_dense_1526, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _changed_1490, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_0fab0187ef1e476e82b18f057f481aab(_active_1480, D, _lo_1467, _hi_1468, __D_bucket_1449_prev_1479, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_in_dense_1526, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _start_1448, _changed_1490, finch_size(_active_1480, 0))
                    else
                        __active_1480_use_dense_1528 = glam_release!(__active_1480_use_dense_1528, glam_args)
                        _changed_1490 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_bucket_1449_prev_1479, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_in_dense_1526, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _changed_1490, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_21f2348e53e34b6b8063967a18bf9241(__active_1480_alt_1524, D, _lo_1467, _hi_1468, __D_bucket_1449_prev_1479, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_in_dense_1526, _G_H_1454, _G_L_1451, _active_1480, _bucket_1465, _delta_1447, _start_1448, _changed_1490, finch_size(__active_1480_alt_1524, 0))
                    end
                end
                _changed_1490 = glam_release!(_changed_1490, glam_args)
                __active_1480_in_alt_1533 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, __active_1480_in_alt_1533, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_6337cac1a95643ccb6a0581e7b4234d8(__active_1480_in_dense_1526, ___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_dense_1536, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __active_1480_in_alt_1533)
                __D_bucket_1449_prev_1479 = glam_release!(__D_bucket_1449_prev_1479, glam_args)
                __active_1480_in_dense_1526 = glam_release!(__active_1480_in_dense_1526, glam_args)
                __active_1480_nnz_count_1527 = glam_release!(__active_1480_nnz_count_1527, glam_args)
                _active_1480 = glam_release!(_active_1480, glam_args)
                if __active_1480_in_alt_1533[]
                    __active_1480_in_alt_1533 = glam_release!(__active_1480_in_alt_1533, glam_args)
                else
                    __active_1480_in_alt_1533 = glam_release!(__active_1480_in_alt_1533, glam_args)
                end
                ___D_reached_1469_new_1489_in_alt_1550 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_1469_new_1489_alt_1534, ___D_reached_1469_new_1489_in_alt_1550, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ) = kernel_59b31ebbf6e4411dbe1a858865f5c53b(___D_reached_1469_new_1489_in_dense_1536, ___D_reached_1469_new_1489_alt_1534, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_in_alt_1550)
                ___D_reached_1469_new_1489_in_dense_1536 = glam_release!(___D_reached_1469_new_1489_in_dense_1536, glam_args)
                if ___D_reached_1469_new_1489_in_alt_1550[]
                    ___D_reached_1469_new_1489_in_alt_1550 = glam_release!(___D_reached_1469_new_1489_in_alt_1550, glam_args)
                    ___D_reached_1469_new_1489_nnz_count_1537 = glam_release!(___D_reached_1469_new_1489_nnz_count_1537, glam_args)
                    __D_reached_1469_new_1489 = glam_release!(__D_reached_1469_new_1489, glam_args)
                    __D_reached_1469_new_1489 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_1469_new_1489_alt_1534, 0), ))
                    ___D_reached_1469_new_1489_nnz_count_1537 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (___D_reached_1469_new_1489_alt_1534, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, ___D_reached_1469_new_1489_nnz_count_1537, ) = kernel_73d5727a27334b0eb787b362d785f939(___D_reached_1469_new_1489_alt_1534, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _delta_1447, _hi_1468, _lo_1467, _start_1448, D, __D_reached_1469_new_1489, ___D_reached_1469_new_1489_nnz_count_1537, finch_size(___D_reached_1469_new_1489_alt_1534, 0))
                else
                    ___D_reached_1469_new_1489_in_alt_1550 = glam_release!(___D_reached_1469_new_1489_in_alt_1550, glam_args)
                end
                _D_bucket_1449 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_heavy_1471 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_1466 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_1473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_1469_new_1489_alt_1534, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_H_1454, _G_L_1451, _bucket_1465, _condition_1473, _delta_1447, _start_1448, D, ) = kernel_f297dc3042424768854f1285eba03488(D, _lo_1467, _hi_1468, _G_H_1454, _bucket_1465, _start_1448, _delta_1447, ___D_reached_1469_new_1489_alt_1534, __D_reached_1469_new_1489, __G_L_1451_stored_1540, __G_L_1451_stored_1546, __active_1480_alt_1524, _G_L_1451, _D_bucket_1449, _D_reached_heavy_1471, _remaining_1466, _condition_1473, finch_size(D, 0))
                _D_bucket_1449 = glam_release!(_D_bucket_1449, glam_args)
                _D_reached_heavy_1471 = glam_release!(_D_reached_heavy_1471, glam_args)
                _hi_1468 = glam_release!(_hi_1468, glam_args)
                _lo_1467 = glam_release!(_lo_1467, glam_args)
                _remaining_1466 = glam_release!(_remaining_1466, glam_args)
            end
            _condition_1473 = glam_release!(_condition_1473, glam_args)
            ___D_reached_1469_new_1489_alt_1534 = glam_release!(___D_reached_1469_new_1489_alt_1534, glam_args)
            ___D_reached_1469_new_1489_nnz_count_1537 = glam_release!(___D_reached_1469_new_1489_nnz_count_1537, glam_args)
            __D_reached_1469_new_1489 = glam_release!(__D_reached_1469_new_1489, glam_args)
            __G_L_1451_stored_1540 = glam_release!(__G_L_1451_stored_1540, glam_args)
            __G_L_1451_stored_1546 = glam_release!(__G_L_1451_stored_1546, glam_args)
            __active_1480_alt_1524 = glam_release!(__active_1480_alt_1524, glam_args)
            _G_H_1454 = glam_release!(_G_H_1454, glam_args)
            _G_L_1451 = glam_release!(_G_L_1451, glam_args)
            _bucket_1465 = glam_release!(_bucket_1465, glam_args)
            _delta_1447 = glam_release!(_delta_1447, glam_args)
            _start_1448 = glam_release!(_start_1448, glam_args)
        end
    else
        _condition_1476 = glam_release!(_condition_1476, glam_args)
        _active_1484 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        _D_prev_1483 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        _init_arg_1496 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        __active_1484_nnz_count_1554 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_1483, _active_1484, _init_arg_1496, D, G, __active_1484_nnz_count_1554, ) = kernel_2f7211a1c5bf46c796fc6b5d1827f91e(D, D_new, G, _active_1484, _D_prev_1483, _init_arg_1496, __active_1484_nnz_count_1554, finch_size(D, 0))
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_1493 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1496[]))), Int(_init_arg_1496[])))
        _init_arg_1496 = glam_release!(_init_arg_1496, glam_args)
        __D_new_new_1493_nnz_count_1565 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_1494 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_1552 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_new_new_1493, _D_prev_1483, _active_1484, _changed_1494, _init_arg_1552, D, G, ) = kernel_1041a12429d3450f9c4c5453d9158544(_active_1484, _D_new_new_1493, _D_prev_1483, D, G, _changed_1494, _init_arg_1552)
        __active_1484_alt_1551 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1552[]))), Int(_init_arg_1552[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1552[])), Finch.PlusOneVector(Int64[])))
        _init_arg_1552 = glam_release!(_init_arg_1552, glam_args)
        __active_1484_in_dense_1553 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_1563 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_1484_alt_1551, __active_1484_in_dense_1553, _D_new_new_1493, _D_prev_1483, _active_1484, _changed_1494, _init_arg_1563, D, G, ) = kernel_12330592afd44c9286d5122103c05234(_D_new_new_1493, __active_1484_alt_1551, _D_prev_1483, _active_1484, _changed_1494, D, G, __active_1484_in_dense_1553, _init_arg_1563)
        __D_new_new_1493_alt_1562 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1563[]))), Int(_init_arg_1563[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1563[])), Finch.PlusOneVector(Int64[])))
        _init_arg_1563 = glam_release!(_init_arg_1563, glam_args)
        __D_new_new_1493_in_dense_1564 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_in_dense_1553, _D_new_new_1493, _D_prev_1483, _active_1484, _changed_1494, D, G, ) = kernel_240fbf0c19f6414c9fe7a62fadc309bf(__D_new_new_1493_alt_1562, __active_1484_alt_1551, __active_1484_in_dense_1553, _D_new_new_1493, _D_prev_1483, _active_1484, _changed_1494, D, G, __D_new_new_1493_in_dense_1564)
        _G_stored_1568 = glam_dimension_size(G, 1)
        _G_stored_1574 = glam_dimension_size(G, 1)
        while _changed_1494[]
            _changed_1494 = glam_release!(_changed_1494, glam_args)
            __D_new_new_1493_in_dense_1564 = glam_release!(__D_new_new_1493_in_dense_1564, glam_args)
            if __active_1484_in_dense_1553[]
                __active_1484_in_dense_1553 = glam_release!(__active_1484_in_dense_1553, glam_args)
                __active_1484_stored_1567 = glam_nnz(_active_1484, __active_1484_nnz_count_1554, 0)
                __D_new_new_1493_est_1569 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_1493_use_dense_1566 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_1493_alt_1562, __D_new_new_1493_use_dense_1566, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_ad672ced1e09448abec3a60039e164ed(__active_1484_stored_1567, G, _G_stored_1568, _D_new_new_1493, __D_new_new_1493_alt_1562, __active_1484_alt_1551, _D_prev_1483, _G_stored_1574, _active_1484, D, __D_new_new_1493_est_1569, __D_new_new_1493_use_dense_1566)
                __D_new_new_1493_est_1569 = glam_release!(__D_new_new_1493_est_1569, glam_args)
                __active_1484_stored_1567 = glam_release!(__active_1484_stored_1567, glam_args)
                if __D_new_new_1493_use_dense_1566[]
                    __D_new_new_1493_nnz_count_1565 = glam_release!(__D_new_new_1493_nnz_count_1565, glam_args)
                    _D_new_new_1493 = glam_release!(_D_new_new_1493, glam_args)
                    _D_new_new_1493 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_1493_nnz_count_1565 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_1493_alt_1562, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, __D_new_new_1493_nnz_count_1565, ) = kernel_ded5cc2eab914568aeb6d3096d1054a4(_active_1484, G, __D_new_new_1493_alt_1562, __active_1484_alt_1551, _D_prev_1483, _G_stored_1568, _G_stored_1574, D, _D_new_new_1493, __D_new_new_1493_nnz_count_1565, finch_size(_active_1484, 0), finch_size(G, 1))
                    __D_new_new_1493_use_dense_1566 = glam_release!(__D_new_new_1493_use_dense_1566, glam_args)
                    __D_new_new_1493_stored_1570 = glam_nnz(_D_new_new_1493, __D_new_new_1493_nnz_count_1565, 0)
                    __D_new_new_1493_use_dense_1566 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_1493_to_sparse_1571 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_1493_alt_1562, __D_new_new_1493_to_sparse_1571, __D_new_new_1493_use_dense_1566, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_8b28c7e7cb9c4e41982561b95ebb7c02(__D_new_new_1493_stored_1570, _D_new_new_1493, __D_new_new_1493_alt_1562, __active_1484_alt_1551, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, __D_new_new_1493_use_dense_1566, __D_new_new_1493_to_sparse_1571)
                    __D_new_new_1493_stored_1570 = glam_release!(__D_new_new_1493_stored_1570, glam_args)
                    if __D_new_new_1493_to_sparse_1571[]
                        __D_new_new_1493_to_sparse_1571 = glam_release!(__D_new_new_1493_to_sparse_1571, glam_args)
                        __D_new_new_1493_alt_1562 = glam_release!(__D_new_new_1493_alt_1562, glam_args)
                        __D_new_new_1493_alt_1562 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_1493, 0), ))
                        (__D_new_new_1493_alt_1562, __D_new_new_1493_use_dense_1566, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_bbe852df9dbf426795cc5f08e277339a(_D_new_new_1493, __D_new_new_1493_use_dense_1566, __active_1484_alt_1551, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, __D_new_new_1493_alt_1562, finch_size(_D_new_new_1493, 0))
                    else
                        __D_new_new_1493_to_sparse_1571 = glam_release!(__D_new_new_1493_to_sparse_1571, glam_args)
                    end
                else
                    __D_new_new_1493_alt_1562 = glam_release!(__D_new_new_1493_alt_1562, glam_args)
                    __D_new_new_1493_alt_1562 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_1493_alt_1562, __D_new_new_1493_use_dense_1566, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_9bc6950be15f4c42a19e1fdb253f12e7(_active_1484, G, __D_new_new_1493_use_dense_1566, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, D, __D_new_new_1493_alt_1562, finch_size(_active_1484, 0), finch_size(G, 1))
                end
                __D_new_new_1493_in_dense_1564 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_fc3d584aaa9545e784e9949a0e64c8d6(__D_new_new_1493_use_dense_1566, __D_new_new_1493_alt_1562, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, __D_new_new_1493_in_dense_1564)
                __D_new_new_1493_use_dense_1566 = glam_release!(__D_new_new_1493_use_dense_1566, glam_args)
            else
                __active_1484_in_dense_1553 = glam_release!(__active_1484_in_dense_1553, glam_args)
                ___active_1484_alt_1551_stored_1573 = glam_dimension_size(__active_1484_alt_1551, 0)
                __D_new_new_1493_est_1575 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_1493_use_dense_1572 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_1493_alt_1562, __D_new_new_1493_use_dense_1572, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_2ede9ab552c34b06b07f23562a6fe501(___active_1484_alt_1551_stored_1573, G, _G_stored_1574, _D_new_new_1493, __D_new_new_1493_alt_1562, __active_1484_alt_1551, _D_prev_1483, _G_stored_1568, _active_1484, D, __D_new_new_1493_est_1575, __D_new_new_1493_use_dense_1572)
                ___active_1484_alt_1551_stored_1573 = glam_release!(___active_1484_alt_1551_stored_1573, glam_args)
                __D_new_new_1493_est_1575 = glam_release!(__D_new_new_1493_est_1575, glam_args)
                if __D_new_new_1493_use_dense_1572[]
                    __D_new_new_1493_nnz_count_1565 = glam_release!(__D_new_new_1493_nnz_count_1565, glam_args)
                    _D_new_new_1493 = glam_release!(_D_new_new_1493, glam_args)
                    _D_new_new_1493 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_1493_nnz_count_1565 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_1493_alt_1562, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, __D_new_new_1493_nnz_count_1565, ) = kernel_ff61f46ee1b24a548cb2a6dac0e9a631(__active_1484_alt_1551, G, __D_new_new_1493_alt_1562, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, _D_new_new_1493, __D_new_new_1493_nnz_count_1565, finch_size(__active_1484_alt_1551, 0), finch_size(G, 1))
                    __D_new_new_1493_use_dense_1572 = glam_release!(__D_new_new_1493_use_dense_1572, glam_args)
                    __D_new_new_1493_stored_1576 = glam_nnz(_D_new_new_1493, __D_new_new_1493_nnz_count_1565, 0)
                    __D_new_new_1493_use_dense_1572 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_1493_to_sparse_1577 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_1493_alt_1562, __D_new_new_1493_to_sparse_1577, __D_new_new_1493_use_dense_1572, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_8b28c7e7cb9c4e41982561b95ebb7c02(__D_new_new_1493_stored_1576, _D_new_new_1493, __D_new_new_1493_alt_1562, __active_1484_alt_1551, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, __D_new_new_1493_use_dense_1572, __D_new_new_1493_to_sparse_1577)
                    __D_new_new_1493_stored_1576 = glam_release!(__D_new_new_1493_stored_1576, glam_args)
                    if __D_new_new_1493_to_sparse_1577[]
                        __D_new_new_1493_to_sparse_1577 = glam_release!(__D_new_new_1493_to_sparse_1577, glam_args)
                        __D_new_new_1493_alt_1562 = glam_release!(__D_new_new_1493_alt_1562, glam_args)
                        __D_new_new_1493_alt_1562 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_1493, 0), ))
                        (__D_new_new_1493_alt_1562, __D_new_new_1493_use_dense_1572, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_bbe852df9dbf426795cc5f08e277339a(_D_new_new_1493, __D_new_new_1493_use_dense_1572, __active_1484_alt_1551, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, __D_new_new_1493_alt_1562, finch_size(_D_new_new_1493, 0))
                    else
                        __D_new_new_1493_to_sparse_1577 = glam_release!(__D_new_new_1493_to_sparse_1577, glam_args)
                    end
                else
                    __D_new_new_1493_alt_1562 = glam_release!(__D_new_new_1493_alt_1562, glam_args)
                    __D_new_new_1493_alt_1562 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_1493_alt_1562, __D_new_new_1493_use_dense_1572, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_2145347b23f349ca87d2ec4095ef153b(__active_1484_alt_1551, G, __D_new_new_1493_use_dense_1572, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, __D_new_new_1493_alt_1562, finch_size(__active_1484_alt_1551, 0), finch_size(G, 1))
                end
                __D_new_new_1493_in_dense_1564 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_fc3d584aaa9545e784e9949a0e64c8d6(__D_new_new_1493_use_dense_1572, __D_new_new_1493_alt_1562, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, __D_new_new_1493_in_dense_1564)
                __D_new_new_1493_use_dense_1572 = glam_release!(__D_new_new_1493_use_dense_1572, glam_args)
            end
            if __D_new_new_1493_in_dense_1564[]
                (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_07364102581b47fc961fa37041983bf0(D, _D_new_new_1493, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, G, finch_size(D, 0))
                _D_stored_1556 = glam_dimension_size(D, 0)
                __D_new_new_1493_stored_1557 = glam_nnz(_D_new_new_1493, __D_new_new_1493_nnz_count_1565, 0)
                __active_1484_est_1558 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_1484_use_dense_1555 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_use_dense_1555, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_4b2f4947f62c469b87e74edac7acea40(_D_stored_1556, __D_new_new_1493_stored_1557, _active_1484, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, D, G, __active_1484_est_1558, __active_1484_use_dense_1555)
                __D_new_new_1493_stored_1557 = glam_release!(__D_new_new_1493_stored_1557, glam_args)
                __active_1484_est_1558 = glam_release!(__active_1484_est_1558, glam_args)
                _D_stored_1556 = glam_release!(_D_stored_1556, glam_args)
                if __active_1484_use_dense_1555[]
                    __active_1484_nnz_count_1554 = glam_release!(__active_1484_nnz_count_1554, glam_args)
                    _active_1484 = glam_release!(_active_1484, glam_args)
                    _active_1484 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_new_new_1493, 0), ))
                    __active_1484_nnz_count_1554 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, __active_1484_nnz_count_1554, ) = kernel_f7ea2aef2cf4417b8699047f00be35bb(_D_new_new_1493, _D_prev_1483, D, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _G_stored_1568, _G_stored_1574, G, _active_1484, __active_1484_nnz_count_1554, finch_size(_D_new_new_1493, 0))
                    __active_1484_use_dense_1555 = glam_release!(__active_1484_use_dense_1555, glam_args)
                    __active_1484_stored_1559 = glam_nnz(_active_1484, __active_1484_nnz_count_1554, 0)
                    __active_1484_use_dense_1555 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_1484_to_sparse_1560 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_to_sparse_1560, __active_1484_use_dense_1555, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_b299e5762c8b488f835fa7dbb63d2529(__active_1484_stored_1559, _active_1484, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, D, G, __active_1484_use_dense_1555, __active_1484_to_sparse_1560)
                    __active_1484_stored_1559 = glam_release!(__active_1484_stored_1559, glam_args)
                    if __active_1484_to_sparse_1560[]
                        __active_1484_to_sparse_1560 = glam_release!(__active_1484_to_sparse_1560, glam_args)
                        __active_1484_alt_1551 = glam_release!(__active_1484_alt_1551, glam_args)
                        __active_1484_alt_1551 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1484, 0), ))
                        (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_use_dense_1555, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_2bcc0f42feb646ffb89e06e3c45aff6d(_active_1484, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_use_dense_1555, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, D, G, __active_1484_alt_1551, finch_size(_active_1484, 0))
                    else
                        __active_1484_to_sparse_1560 = glam_release!(__active_1484_to_sparse_1560, glam_args)
                    end
                else
                    __active_1484_alt_1551 = glam_release!(__active_1484_alt_1551, glam_args)
                    __active_1484_alt_1551 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_1493, 0), ))
                    (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_use_dense_1555, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_aff44515be83417aab96243db1a38c4d(_D_new_new_1493, _D_prev_1483, D, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_use_dense_1555, _G_stored_1568, _G_stored_1574, _active_1484, G, __active_1484_alt_1551, finch_size(_D_new_new_1493, 0))
                end
            else
                (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_9f30d7e46428485084cd4bf8243e1125(D, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, G, finch_size(D, 0))
                _D_stored_1556 = glam_dimension_size(D, 0)
                __D_new_new_1493_stored_1557 = glam_dimension_size(__D_new_new_1493_alt_1562, 0)
                __active_1484_est_1558 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_1484_use_dense_1555 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_use_dense_1555, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_4b2f4947f62c469b87e74edac7acea40(_D_stored_1556, __D_new_new_1493_stored_1557, _active_1484, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, D, G, __active_1484_est_1558, __active_1484_use_dense_1555)
                __D_new_new_1493_stored_1557 = glam_release!(__D_new_new_1493_stored_1557, glam_args)
                __active_1484_est_1558 = glam_release!(__active_1484_est_1558, glam_args)
                _D_stored_1556 = glam_release!(_D_stored_1556, glam_args)
                if __active_1484_use_dense_1555[]
                    __active_1484_nnz_count_1554 = glam_release!(__active_1484_nnz_count_1554, glam_args)
                    _active_1484 = glam_release!(_active_1484, glam_args)
                    _active_1484 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_new_new_1493_alt_1562, 0), ))
                    __active_1484_nnz_count_1554 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, __active_1484_nnz_count_1554, ) = kernel_5f8cf5aa46e74b88a02c1ab15f18b095(__D_new_new_1493_alt_1562, _D_prev_1483, D, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _G_stored_1568, _G_stored_1574, G, _active_1484, __active_1484_nnz_count_1554, finch_size(__D_new_new_1493_alt_1562, 0))
                    __active_1484_use_dense_1555 = glam_release!(__active_1484_use_dense_1555, glam_args)
                    __active_1484_stored_1559 = glam_nnz(_active_1484, __active_1484_nnz_count_1554, 0)
                    __active_1484_use_dense_1555 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_1484_to_sparse_1560 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_to_sparse_1560, __active_1484_use_dense_1555, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_b299e5762c8b488f835fa7dbb63d2529(__active_1484_stored_1559, _active_1484, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, D, G, __active_1484_use_dense_1555, __active_1484_to_sparse_1560)
                    __active_1484_stored_1559 = glam_release!(__active_1484_stored_1559, glam_args)
                    if __active_1484_to_sparse_1560[]
                        __active_1484_to_sparse_1560 = glam_release!(__active_1484_to_sparse_1560, glam_args)
                        __active_1484_alt_1551 = glam_release!(__active_1484_alt_1551, glam_args)
                        __active_1484_alt_1551 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1484, 0), ))
                        (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_use_dense_1555, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_2bcc0f42feb646ffb89e06e3c45aff6d(_active_1484, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_use_dense_1555, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, D, G, __active_1484_alt_1551, finch_size(_active_1484, 0))
                    else
                        __active_1484_to_sparse_1560 = glam_release!(__active_1484_to_sparse_1560, glam_args)
                    end
                else
                    __active_1484_alt_1551 = glam_release!(__active_1484_alt_1551, glam_args)
                    __active_1484_alt_1551 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_1493_alt_1562, 0), ))
                    (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_use_dense_1555, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_5b35f3ba5c034381b010ab8165464094(__D_new_new_1493_alt_1562, _D_prev_1483, D, __D_new_new_1493_in_dense_1564, __active_1484_use_dense_1555, _D_new_new_1493, _G_stored_1568, _G_stored_1574, _active_1484, G, __active_1484_alt_1551, finch_size(__D_new_new_1493_alt_1562, 0))
                end
            end
            __active_1484_in_dense_1553 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_in_dense_1553, __active_1484_use_dense_1555, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, ) = kernel_a69f414440114bb88a57cd2e659e66f6(__active_1484_use_dense_1555, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, D, G, __active_1484_in_dense_1553)
            if __active_1484_use_dense_1555[]
                __active_1484_use_dense_1555 = glam_release!(__active_1484_use_dense_1555, glam_args)
                _changed_1494 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_in_dense_1553, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, _changed_1494, D, G, ) = kernel_4550a84ffee64739b9e7494e0500cbdc(_active_1484, D, _D_prev_1483, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_in_dense_1553, _D_new_new_1493, _G_stored_1568, _G_stored_1574, G, _changed_1494, finch_size(_active_1484, 0))
            else
                __active_1484_use_dense_1555 = glam_release!(__active_1484_use_dense_1555, glam_args)
                _changed_1494 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_alt_1551, __active_1484_in_dense_1553, _D_new_new_1493, _D_prev_1483, _G_stored_1568, _G_stored_1574, _active_1484, _changed_1494, D, G, ) = kernel_6ee813ae56584bdb928bdfbc5b1dc45c(__active_1484_alt_1551, D, _D_prev_1483, __D_new_new_1493_alt_1562, __D_new_new_1493_in_dense_1564, __active_1484_in_dense_1553, _D_new_new_1493, _G_stored_1568, _G_stored_1574, _active_1484, G, _changed_1494, finch_size(__active_1484_alt_1551, 0))
            end
        end
        _changed_1494 = glam_release!(_changed_1494, glam_args)
        __active_1484_in_alt_1561 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_1493_in_dense_1564, __active_1484_in_alt_1561, D, ) = kernel_8c9195085fac4f1bac4e499322a09864(__active_1484_in_dense_1553, __D_new_new_1493_in_dense_1564, D, __active_1484_in_alt_1561)
        __D_new_new_1493_alt_1562 = glam_release!(__D_new_new_1493_alt_1562, glam_args)
        __D_new_new_1493_nnz_count_1565 = glam_release!(__D_new_new_1493_nnz_count_1565, glam_args)
        __active_1484_alt_1551 = glam_release!(__active_1484_alt_1551, glam_args)
        __active_1484_in_dense_1553 = glam_release!(__active_1484_in_dense_1553, glam_args)
        __active_1484_nnz_count_1554 = glam_release!(__active_1484_nnz_count_1554, glam_args)
        _D_new_new_1493 = glam_release!(_D_new_new_1493, glam_args)
        _D_prev_1483 = glam_release!(_D_prev_1483, glam_args)
        _G_stored_1568 = glam_release!(_G_stored_1568, glam_args)
        _G_stored_1574 = glam_release!(_G_stored_1574, glam_args)
        _active_1484 = glam_release!(_active_1484, glam_args)
        if __active_1484_in_alt_1561[]
            __active_1484_in_alt_1561 = glam_release!(__active_1484_in_alt_1561, glam_args)
        else
            __active_1484_in_alt_1561 = glam_release!(__active_1484_in_alt_1561, glam_args)
        end
        __D_new_new_1493_in_alt_1578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_1493_in_alt_1578, D, ) = kernel_b4ac099258534c358d08280ce3a2077d(__D_new_new_1493_in_dense_1564, D, __D_new_new_1493_in_alt_1578)
        __D_new_new_1493_in_dense_1564 = glam_release!(__D_new_new_1493_in_dense_1564, glam_args)
        if __D_new_new_1493_in_alt_1578[]
            __D_new_new_1493_in_alt_1578 = glam_release!(__D_new_new_1493_in_alt_1578, glam_args)
        else
            __D_new_new_1493_in_alt_1578 = glam_release!(__D_new_new_1493_in_alt_1578, glam_args)
        end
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
