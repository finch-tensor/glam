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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1090 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1090, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#1120 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#1121 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#1121, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{true, Bool}(true)
        v4 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_b85e05af865e4da5b670dfd5e2000441_scalars(v0,v1,v2,v3,v4,v6,v7)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v3 .= true
        for v8 = 1:v6
            for v9 = 1:v7
                v3[] &= (0 <= v2[v9,v8])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v3[]
        return v4,v0,v2
    end
end)

function kernel_b85e05af865e4da5b670dfd5e2000441(v0, v1, v2, v3, v4, v6, v7)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{true, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_results = kernel_b85e05af865e4da5b670dfd5e2000441_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v6, v7)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#1092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1093 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#1095 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#1092, #init_arg#1095, #start#1093, D, G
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

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#1092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#1094 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#1093 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#1102 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#1119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#1094, #condition#1119, #delta#1092, #start#1093, D, G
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

# block kernel 4
# arguments: #delta#1092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1093 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1103 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#1104 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1109 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#1103, #condition#1109, #delta#1092, #start#1093, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{Inf, Float64}(Inf)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_1da56f3550c0499cbf089716ddc4b498_scalars(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

function kernel_1da56f3550c0499cbf089716ddc4b498(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_1da56f3550c0499cbf089716ddc4b498_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: #start#1093 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#1103 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#1105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1106 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#1122 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#1103, #changed#1122, #delta#1092, #hi#1106, #lo#1105, #start#1093, D, G
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_291d02ba3a8b4992a1f64a2abc3ee286_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7[] := true
        return v1,v7,v2,v6,v5,v0,v3,v4
    end
end)

function kernel_291d02ba3a8b4992a1f64a2abc3ee286(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_291d02ba3a8b4992a1f64a2abc3ee286_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1106 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1103 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1093 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#1123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#1094 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#1107 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#1122 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#1103, #changed#1122, #delta#1092, #hi#1106, #lo#1105, #start#1093, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{Inf, Float64}(Inf)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = 1
    Finch.@finch_kernel function kernel_b5b655bc77cb45e796728a085680a397_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7 .= Inf
        v8 .= Inf
        for v17 = 1:v11
            let v18 = v0[v17]
                v7[v17] <<Finch.initwrite(Inf)>>= v18
                v8[v17] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v18 >= v1[]),(v18 < v2[])),v18,Inf)
            end
        end
        v9 .= Inf
        for v19 = 1:v11
            let v20 = v8[v19]
                if !isequal(v20,Inf)
                    for v21 = 1:v11
                        let v22 = v3[v21,v19]
                            if !isequal((v20 + v22),Inf)
                                v9[v21] <<min>>= (v20 + v22)
                            end
                        end
                    end
                end
            end
        end
        for v23 = 1:v11
            v0[v23] <<min>>= v9[v23]
        end
        v10 .= false
        for v24 = 1:v11
            v10[] |= !isequal(v0[v24],v7[v24])
        end
        return v4,v10,v5,v2,v1,v6,v0,v3
    end
end)

function kernel_b5b655bc77cb45e796728a085680a397(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_b5b655bc77cb45e796728a085680a397_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 7
# arguments: #bucket#1103 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#1093 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#1092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#1104 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1109 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#1103, #condition#1109, #delta#1092, #start#1093, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{Inf, Float64}(Inf)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
    Finch.@finch_kernel function kernel_0589b7a0066d4da6a425e1809a8bf9ca_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v0[] += 1
        v5 .= 0
        for v10 = 1:v7
            let v11 = v1[v10]
                v5[] += Finch.and((v11 >= (v2[] + (v0[] * v3[]))),!isequal(v11,Inf))
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v0,v6,v3,v2,v1,v4
    end
end)

function kernel_0589b7a0066d4da6a425e1809a8bf9ca(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_0589b7a0066d4da6a425e1809a8bf9ca_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: #delta#1092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#1094 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#1093 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#1096 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#1099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1110 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#1111 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1118 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#1094, #G_H#1099, #G_L#1096, #bucket#1110, #condition#1118, #delta#1092, #start#1093, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_9de50a66079f46108afca4576723332b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v5 .= Inf
        v6 .= Inf
        for v18 = 1:v10
            for v19 = 1:v11
                let v20 = v1[v19,v18]
                    if !isequal(ifelse(!((v0[] <= v20)),v20,Inf),Inf)
                        v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v20)),v20,Inf)
                    end
                    if !isequal(ifelse((v0[] <= v20),v20,Inf),Inf)
                        v6[v19,v18] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v20),v20,Inf)
                    end
                end
            end
        end
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v2,v6,v5,v7,v9,v0,v3,v4
    end
end)

function kernel_9de50a66079f46108afca4576723332b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_9de50a66079f46108afca4576723332b_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: #start#1093 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#1110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#1094 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#1099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1096 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#1125 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#1094, #G_H#1099, #G_L#1096, #bucket#1110, #changed#1125, #delta#1092, #hi#1113, #lo#1112, #start#1093, D
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_11e3629087d24775891bbc073c879c8f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

function kernel_11e3629087d24775891bbc073c879c8f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_11e3629087d24775891bbc073c879c8f_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#1096 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#1099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1093 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#1126 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#1094 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#1114 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#1125 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#1094, #G_H#1099, #G_L#1096, #bucket#1110, #changed#1125, #delta#1092, #hi#1113, #lo#1112, #start#1093, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
    Finch.@finch_kernel function kernel_f53de7e1e1934240a7f07f23ac39d4d7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v8 .= Inf
        v9 .= Inf
        for v20 = 1:v12
            let v21 = v0[v20]
                v8[v20] <<Finch.initwrite(Inf)>>= v21
                v9[v20] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v21 >= v1[]),(v21 < v2[])),v21,Inf)
            end
        end
        v10 .= Inf
        for v22 = 1:v12
            let v23 = v9[v22]
                if !isequal(v23,Inf)
                    for v24 = 1:v12
                        let v25 = v3[v24,v22]
                            if !isequal((v23 + v25),Inf)
                                v10[v24] <<min>>= (v23 + v25)
                            end
                        end
                    end
                end
            end
        end
        for v26 = 1:v12
            v0[v26] <<min>>= v10[v26]
        end
        v11 .= false
        for v27 = 1:v12
            v11[] |= !isequal(v0[v27],v8[v27])
        end
        return v9,v4,v3,v5,v11,v6,v2,v1,v7,v0
    end
end)

function kernel_f53de7e1e1934240a7f07f23ac39d4d7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_f53de7e1e1934240a7f07f23ac39d4d7_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 11
# arguments: #D_bucket#1094 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#1099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1110 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#1093 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#1092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#1096 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#1116 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#1111 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1118 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#1094, #G_H#1099, #G_L#1096, #bucket#1110, #condition#1118, #delta#1092, #start#1093, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_69b0a710bdde43049c9cab1db4620ae6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v7 .= Inf
        for v17 = 1:v10
            let v18 = v0[v17]
                if !isequal(v18,Inf)
                    for v19 = 1:v12
                        let v20 = v1[v19,v17]
                            if !isequal((v18 + v20),Inf)
                                v7[v19] <<min>>= (v18 + v20)
                            end
                        end
                    end
                end
            end
        end
        for v21 = 1:v12
            v2[v21] <<min>>= v7[v21]
        end
        v3[] += 1
        v8 .= 0
        for v22 = 1:v12
            let v23 = v2[v22]
                v8[] += Finch.and((v23 >= (v4[] + (v3[] * v5[]))),!isequal(v23,Inf))
            end
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v6,v3,v9,v5,v4,v2
    end
end)

function kernel_69b0a710bdde43049c9cab1db4620ae6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_69b0a710bdde43049c9cab1db4620ae6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1128 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#1128, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3f7a119aa2254f0faffc28dd509a2b03_scalars(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

function kernel_3f7a119aa2254f0faffc28dd509a2b03(v0, v1, v2)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_3f7a119aa2254f0faffc28dd509a2b03_scalars(v0, v1, glam_s_v2)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#1129 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#1128 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#1128, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = 1
    Finch.@finch_kernel function kernel_6380831f52af4c69a30ce2eb28c07ea9_scalars(v0,v1,v2,v3,v4,v5)
        v2 .= Inf
        v3 .= Inf
        for v10 = 1:v5
            let v11 = v0[v10]
                v2[v10] <<Finch.initwrite(Inf)>>= v11
                if !isequal(v11,Inf)
                    for v12 = 1:v5
                        v3[v12] <<min>>= (v11 + v1[v12,v10])
                    end
                end
            end
        end
        for v13 = 1:v5
            v0[v13] <<min>>= v3[v13]
        end
        v4 .= false
        for v14 = 1:v5
            v4[] |= !isequal(v0[v14],v2[v14])
        end
        return v4,v0,v1
    end
end)

function kernel_6380831f52af4c69a30ce2eb28c07ea9(v0, v1, v2, v3, v4, v5)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_results = kernel_6380831f52af4c69a30ce2eb28c07ea9_scalars(v0, v1, v2, v3, glam_s_v4, v5)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x, glam_results)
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
    local _init_arg_1090, D, _ok_1120, _condition_1121, _delta_1092, _start_1093, _init_arg_1095, _D_bucket_1094, _ok_1102, _condition_1119, _bucket_1103, _remaining_1104, _condition_1109, _lo_1105, _hi_1106, _changed_1122, _D_prev_1123, _D_reached_1107, _G_L_1096, _G_H_1099, _bucket_1110, _remaining_1111, _condition_1118, _lo_1112, _hi_1113, _changed_1125, _D_prev_1126, _D_reached_1114, _D_reached_heavy_1116, _changed_1128, _D_prev_1129, D_new
    glam_args = (G, source, )
    _init_arg_1090 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1090, G, source, ) = kernel_60e8343d939d410abe971edf501ad54f(G, source, _init_arg_1090)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1090[]))), Int(_init_arg_1090[])))
    _init_arg_1090 = glam_release!(_init_arg_1090, glam_args)
    _ok_1120 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_1121 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_1121, D, G, ) = kernel_b85e05af865e4da5b670dfd5e2000441(D, source, G, _ok_1120, _condition_1121, finch_size(G, 0), finch_size(G, 1))
    _ok_1120 = glam_release!(_ok_1120, glam_args)
    if _condition_1121[]
        _condition_1121 = glam_release!(_condition_1121, glam_args)
        _delta_1092 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_1093 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_1095 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_1092, _init_arg_1095, _start_1093, D, G, ) = kernel_c1835600db894289a4e1848a8697f5bb(D, G, _delta_1092, _start_1093, _init_arg_1095, finch_size(D, 0))
        _D_bucket_1094 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1095[]))), Int(_init_arg_1095[])))
        _init_arg_1095 = glam_release!(_init_arg_1095, glam_args)
        _ok_1102 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_1119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_1094, _condition_1119, _delta_1092, _start_1093, D, G, ) = kernel_5e14f735178e46b19d48ece029e80a0a(G, _delta_1092, _D_bucket_1094, _start_1093, D, _ok_1102, _condition_1119, finch_size(G, 0), finch_size(G, 1))
        _ok_1102 = glam_release!(_ok_1102, glam_args)
        if _condition_1119[]
            _condition_1119 = glam_release!(_condition_1119, glam_args)
            _bucket_1103 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_1104 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_1109 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_1103, _condition_1109, _delta_1092, _start_1093, D, G, ) = kernel_1da56f3550c0499cbf089716ddc4b498(_delta_1092, _start_1093, D, G, _bucket_1103, _remaining_1104, _condition_1109)
            _D_bucket_1094 = glam_release!(_D_bucket_1094, glam_args)
            _remaining_1104 = glam_release!(_remaining_1104, glam_args)
            while _condition_1109[]
                _condition_1109 = glam_release!(_condition_1109, glam_args)
                _lo_1105 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_1106 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_1122 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_1103, _changed_1122, _delta_1092, _hi_1106, _lo_1105, _start_1093, D, G, ) = kernel_291d02ba3a8b4992a1f64a2abc3ee286(_start_1093, _bucket_1103, _delta_1092, D, G, _lo_1105, _hi_1106, _changed_1122)
                while _changed_1122[]
                    _changed_1122 = glam_release!(_changed_1122, glam_args)
                    _D_prev_1123 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_1094 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_1107 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_1122 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_bucket_1103, _changed_1122, _delta_1092, _hi_1106, _lo_1105, _start_1093, D, G, ) = kernel_b5b655bc77cb45e796728a085680a397(D, _lo_1105, _hi_1106, G, _bucket_1103, _delta_1092, _start_1093, _D_prev_1123, _D_bucket_1094, _D_reached_1107, _changed_1122, finch_size(D, 0))
                    _D_bucket_1094 = glam_release!(_D_bucket_1094, glam_args)
                    _D_prev_1123 = glam_release!(_D_prev_1123, glam_args)
                    _D_reached_1107 = glam_release!(_D_reached_1107, glam_args)
                end
                _changed_1122 = glam_release!(_changed_1122, glam_args)
                _remaining_1104 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_1109 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_1103, _condition_1109, _delta_1092, _start_1093, D, G, ) = kernel_0589b7a0066d4da6a425e1809a8bf9ca(_bucket_1103, D, _start_1093, _delta_1092, G, _remaining_1104, _condition_1109, finch_size(D, 0))
                _hi_1106 = glam_release!(_hi_1106, glam_args)
                _lo_1105 = glam_release!(_lo_1105, glam_args)
                _remaining_1104 = glam_release!(_remaining_1104, glam_args)
            end
            _condition_1109 = glam_release!(_condition_1109, glam_args)
            _bucket_1103 = glam_release!(_bucket_1103, glam_args)
            _delta_1092 = glam_release!(_delta_1092, glam_args)
            _start_1093 = glam_release!(_start_1093, glam_args)
        else
            _condition_1119 = glam_release!(_condition_1119, glam_args)
            _G_L_1096 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_1099 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_1110 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_1111 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_1118 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_1094, _G_H_1099, _G_L_1096, _bucket_1110, _condition_1118, _delta_1092, _start_1093, D, ) = kernel_9de50a66079f46108afca4576723332b(_delta_1092, G, _D_bucket_1094, _start_1093, D, _G_L_1096, _G_H_1099, _bucket_1110, _remaining_1111, _condition_1118, finch_size(G, 0), finch_size(G, 1))
            _remaining_1111 = glam_release!(_remaining_1111, glam_args)
            while _condition_1118[]
                _condition_1118 = glam_release!(_condition_1118, glam_args)
                _lo_1112 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_1113 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_1125 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_1094, _G_H_1099, _G_L_1096, _bucket_1110, _changed_1125, _delta_1092, _hi_1113, _lo_1112, _start_1093, D, ) = kernel_11e3629087d24775891bbc073c879c8f(_start_1093, _bucket_1110, _delta_1092, _D_bucket_1094, _G_H_1099, _G_L_1096, D, _lo_1112, _hi_1113, _changed_1125)
                while _changed_1125[]
                    _changed_1125 = glam_release!(_changed_1125, glam_args)
                    _D_bucket_1094 = glam_release!(_D_bucket_1094, glam_args)
                    _D_prev_1126 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_1094 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_1114 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_1125 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_D_bucket_1094, _G_H_1099, _G_L_1096, _bucket_1110, _changed_1125, _delta_1092, _hi_1113, _lo_1112, _start_1093, D, ) = kernel_f53de7e1e1934240a7f07f23ac39d4d7(D, _lo_1112, _hi_1113, _G_L_1096, _G_H_1099, _bucket_1110, _delta_1092, _start_1093, _D_prev_1126, _D_bucket_1094, _D_reached_1114, _changed_1125, finch_size(D, 0))
                    _D_prev_1126 = glam_release!(_D_prev_1126, glam_args)
                    _D_reached_1114 = glam_release!(_D_reached_1114, glam_args)
                end
                _changed_1125 = glam_release!(_changed_1125, glam_args)
                _D_reached_heavy_1116 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_1099, 1), ))
                _remaining_1111 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_1118 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_1094, _G_H_1099, _G_L_1096, _bucket_1110, _condition_1118, _delta_1092, _start_1093, D, ) = kernel_69b0a710bdde43049c9cab1db4620ae6(_D_bucket_1094, _G_H_1099, D, _bucket_1110, _start_1093, _delta_1092, _G_L_1096, _D_reached_heavy_1116, _remaining_1111, _condition_1118, finch_size(_D_bucket_1094, 0), finch_size(_G_H_1099, 1))
                _D_reached_heavy_1116 = glam_release!(_D_reached_heavy_1116, glam_args)
                _hi_1113 = glam_release!(_hi_1113, glam_args)
                _lo_1112 = glam_release!(_lo_1112, glam_args)
                _remaining_1111 = glam_release!(_remaining_1111, glam_args)
            end
            _condition_1118 = glam_release!(_condition_1118, glam_args)
            _D_bucket_1094 = glam_release!(_D_bucket_1094, glam_args)
            _G_H_1099 = glam_release!(_G_H_1099, glam_args)
            _G_L_1096 = glam_release!(_G_L_1096, glam_args)
            _bucket_1110 = glam_release!(_bucket_1110, glam_args)
            _delta_1092 = glam_release!(_delta_1092, glam_args)
            _start_1093 = glam_release!(_start_1093, glam_args)
        end
    else
        _condition_1121 = glam_release!(_condition_1121, glam_args)
        _changed_1128 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_1128, D, G, ) = kernel_3f7a119aa2254f0faffc28dd509a2b03(D, G, _changed_1128)
        while _changed_1128[]
            _changed_1128 = glam_release!(_changed_1128, glam_args)
            _D_prev_1129 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _changed_1128 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_changed_1128, D, G, ) = kernel_6380831f52af4c69a30ce2eb28c07ea9(D, G, _D_prev_1129, D_new, _changed_1128, finch_size(D, 0))
            _D_prev_1129 = glam_release!(_D_prev_1129, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_1128 = glam_release!(_changed_1128, glam_args)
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
