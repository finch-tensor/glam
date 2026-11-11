module Glam_kcore_all

using Finch

const GLAM_ARG_NAMES = ("G", )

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

# Random numbers inside Finch kernels, as LAGraph makes them (LAGraph_Random.c).
# The states are the 64 bits of an Int64 or UInt64 as an unsigned integer, so
# >> is a logical shift and arithmetic wraps. An Int64 state is reinterpreted,
# returning the Int64 with the bits of the result.

# The state after x of the xorshift64 generator (Marsaglia, "Xorshift RNGs",
# 2003), as LAGraph_Random_Next advances its states.
@inline function glam_xorshift64(x::Union{Int64, UInt64})
    s = x % UInt64
    s ⊻= s << 13
    s ⊻= s >> 7
    s ⊻= s << 17
    return s % typeof(x)
end

# splitmix64 (mix64variant13) of x, the state LAGraph_Random_Seed gives the
# entry i of its State vector for seed when x = i + seed.
@inline function glam_splitmix64(x::Union{Int64, UInt64})
    z = (x % UInt64) + 0x9E3779B97F4A7C15
    z = (z ⊻ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ⊻ (z >> 27)) * 0x94D049BB133111EB
    return (z ⊻ (z >> 31)) % typeof(x)
end

# a, as an unsigned integer, divided by b in Float64, as C divides a uint64_t
# cast to double.
@inline glam_udiv(a::Union{Int64, UInt64}, b) = Float64(a % UInt64) / Float64(b)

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#28577 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#28577, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_bb3c0ff7d9a04980bc6b072f4e84e762_scalars(v0,v1)
        v1[] := finch_size(v0,0)
        return v1,v0
    end
end)

function kernel_bb3c0ff7d9a04980bc6b072f4e84e762(v0, v1)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_results = kernel_bb3c0ff7d9a04980bc6b072f4e84e762_scalars(v0, glam_s_v1)
    glam_scalar_store!(v1, glam_s_v1)
    return map(x -> x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #init_arg#28579 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#28579, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_b7f5d2b0f0f4439f9cc5b2e3cd3bb266_scalars(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

function kernel_b7f5d2b0f0f4439f9cc5b2e3cd3bb266(v0, v1, v2)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_b7f5d2b0f0f4439f9cc5b2e3cd3bb266_scalars(v0, v1, glam_s_v2)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28581 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#28588 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_count#28590 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#28581, #init_arg#28588, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#28590
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_fc2dde8a4d32417b806b1ab95b73fe90_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v3 .= 0
        for v16 = 1:v10
            for v17 = 1:v11
                v3[v16] += v0[v17,v16]
            end
        end
        v4 .= false
        v9 .= 0
        for v18 = 1:v10
            let v19 = v3[v18]
                v4[v18] <<Finch.initwrite(false)>>= (v19 > 0)
                v9[] += !isequal((v19 > 0),false)
            end
        end
        v5 .= 0
        for v20 = 1:v10
            v5[] += v4[v20]
        end
        v6[] := 0
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v5[] > 0)
        v8[] := finch_size(v4,0)
        return v7,v8,v0,v1,v3,v2,v6,v4,v5,v9
    end
end)

function kernel_fc2dde8a4d32417b806b1ab95b73fe90(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_fc2dde8a4d32417b806b1ab95b73fe90_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #condition#28581 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28602 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#28581, #init_arg#28602, #remaining_alt#28587, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_7786baab5b424d359264bd5fc8fcc454_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := finch_size(v0,0)
        return v1,v9,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_7786baab5b424d359264bd5fc8fcc454(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_7786baab5b424d359264bd5fc8fcc454_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 4
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28582 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#28582, #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_ff2cda8b91974a1cbcc32f33f8e1b3be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v0[] += 1
        v8 .= false
        for v21 = 1:v13
            let v22 = v1[v21]
                if !isequal(isequal(v22,v0[]),false)
                    v8[v21] <<Finch.initwrite(false)>>= isequal(v22,v0[])
                end
            end
        end
        v9 .= 0
        for v23 = 1:v13
            v9[] += v8[v23]
        end
        for v24 = 1:v14
            if v2[v24]
                v3[v24] := v0[]
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        v11[] := true
        v12[] := false
        return v10,v4,v12,v5,v11,v6,v3,v1,v8,v9,v0,v2,v7
    end
end)

function kernel_ff2cda8b91974a1cbcc32f33f8e1b3be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_ff2cda8b91974a1cbcc32f33f8e1b3be_scalars(glam_s_v0, v1, v2, v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#28573 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_9ca42dfcd7b24227a3ef2c41bfd45498_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_9ca42dfcd7b24227a3ef2c41bfd45498(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_9ca42dfcd7b24227a3ef2c41bfd45498_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: #remaining_stored#28592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#28593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_303d246e02044ce686bcf053412398ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min(min(v0[],max(finch_size(v1,0),1)),finch_size(v2,0))
        v12[] := (v11[] > (0.04 * finch_size(v2,0)))
        return v1,v3,v4,v12,v5,v6,v7,v8,v9,v2,v10
    end
end)

function kernel_303d246e02044ce686bcf053412398ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_303d246e02044ce686bcf053412398ce_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_count#28590 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_delta#28854 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#28590
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_c302b78b4a6648a49576f6c1f2ae9d2e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += Finch.and(v0[v20],v1[v20])
        end
        v10[] += -(v11[])
        for v21 = 1:v12
            v0[v21] &= !(v1[v21])
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10
    end
end)

function kernel_c302b78b4a6648a49576f6c1f2ae9d2e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_c302b78b4a6648a49576f6c1f2ae9d2e_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 8
# arguments: #remaining_stored#28594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#28595 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_to_sparse#28595, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_04bd497efc0d427d970cefa053b4a318_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * finch_size(v1,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v12,v11,v5,v6,v7,v8,v9,v1,v10
    end
end)

function kernel_04bd497efc0d427d970cefa053b4a318(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_04bd497efc0d427d970cefa053b4a318_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_8eaed2360ae64e34ae095aec8eb41cea_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            let v20 = v0[v19]
                if !isequal(v20,false)
                    v10[v19] <<Finch.initwrite(false)>>= v20
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_8eaed2360ae64e34ae095aec8eb41cea(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_8eaed2360ae64e34ae095aec8eb41cea_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_b746163757be4f80b0e810a03e478c68_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            let v20 = v1[v19]
                let v21 = v0[v19]
                    if !isequal(Finch.and(v21,!(v20)),false)
                        v10[v19] <<Finch.initwrite(false)>>= Finch.and(v21,!(v20))
                    end
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_b746163757be4f80b0e810a03e478c68(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_b746163757be4f80b0e810a03e478c68_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 11
# arguments: ##remaining_alt#28587_stored#28596 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#28597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_303d246e02044ce686bcf053412398ce

# block kernel 12
# arguments: #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#28590 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#28590
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_cb25656683484006a3441d5ef7f226ee_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        v10 .= 0
        for v19 = 1:v11
            let v20 = v1[v19]
                let v21 = v0[v19]
                    v9[v19] <<Finch.initwrite(false)>>= Finch.and(v21,!(v20))
                    v10[] += !isequal(Finch.and(v21,!(v20)),false)
                end
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v9,v8,v10
    end
end)

function kernel_cb25656683484006a3441d5ef7f226ee(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_cb25656683484006a3441d5ef7f226ee_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 13
# arguments: #remaining_stored#28598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#28599 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_to_sparse#28599, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_04bd497efc0d427d970cefa053b4a318

# block kernel 14
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_8eaed2360ae64e34ae095aec8eb41cea

# block kernel 15
# arguments: #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_887e7c7c9669463cb4b81081616d73eb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v19 = 1:v11
            v0[v19] &= !(v1[v19])
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_887e7c7c9669463cb4b81081616d73eb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_887e7c7c9669463cb4b81081616d73eb_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 16
# arguments: #remaining_stored#28592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#28615 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#28593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0d5272232e4b492c9f6de2487c048988_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(min(v0[],max((finch_size(v1,0) - v2[]),1)),finch_size(v3,0))
        v13[] := (v12[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v6,v13,v7,v8,v9,v1,v10,v3,v11
    end
end)

function kernel_0d5272232e4b492c9f6de2487c048988(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_0d5272232e4b492c9f6de2487c048988_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 17
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_count#28590 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_delta#29182 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#28590
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_35a218987a4c420ba89f80028fc443d6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += Finch.and(v0[v20],v1[v20])
        end
        v10[] += -(v11[])
        for v21 = 1:v12
            v0[v21] &= !(v1[v21])
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v0,v9,v10
    end
end)

function kernel_35a218987a4c420ba89f80028fc443d6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_35a218987a4c420ba89f80028fc443d6_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 18
# arguments: #remaining_stored#28594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#28595 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_to_sparse#28595, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_04bd497efc0d427d970cefa053b4a318

# block kernel 19
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_8eaed2360ae64e34ae095aec8eb41cea

# block kernel 20
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_466e52aa751c431a83d9f2f2b879d559_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            let v20 = v1[v19]
                let v21 = v0[v19]
                    if !isequal(Finch.and(v21,!(v20)),false)
                        v10[v19] <<Finch.initwrite(false)>>= Finch.and(v21,!(v20))
                    end
                end
            end
        end
        return v2,v3,v10,v4,v5,v6,v7,v1,v8,v0,v9
    end
end)

function kernel_466e52aa751c431a83d9f2f2b879d559(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_466e52aa751c431a83d9f2f2b879d559_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 21
# arguments: ##remaining_alt#28587_stored#28596 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#28615 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#28597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_0d5272232e4b492c9f6de2487c048988

# block kernel 22
# arguments: #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#28590 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#28590
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_1e74dfd33fd0490f8fd34afe9d5f6bbf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        v10 .= 0
        for v19 = 1:v11
            let v20 = v1[v19]
                let v21 = v0[v19]
                    v9[v19] <<Finch.initwrite(false)>>= Finch.and(v21,!(v20))
                    v10[] += !isequal(Finch.and(v21,!(v20)),false)
                end
            end
        end
        return v2,v3,v0,v4,v5,v6,v1,v7,v9,v8,v10
    end
end)

function kernel_1e74dfd33fd0490f8fd34afe9d5f6bbf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_1e74dfd33fd0490f8fd34afe9d5f6bbf_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 23
# arguments: #remaining_stored#28598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#28599 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_to_sparse#28599, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_04bd497efc0d427d970cefa053b4a318

# block kernel 24
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_8eaed2360ae64e34ae095aec8eb41cea

# block kernel 25
# arguments: #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_0a91ba7df5e84baeb0471c845e38890f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v19 = 1:v11
            v0[v19] &= !(v1[v19])
        end
        return v2,v3,v0,v4,v5,v6,v7,v1,v8,v9,v10
    end
end)

function kernel_0a91ba7df5e84baeb0471c845e38890f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_0a91ba7df5e84baeb0471c845e38890f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 26
# arguments: #remaining_use_dense#28591 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_in_dense#28589, #remaining_use_dense#28591, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a3da6d788d2547b88fff50460ccc7abb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_a3da6d788d2547b88fff50460ccc7abb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_a3da6d788d2547b88fff50460ccc7abb_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 27
# arguments: #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#28601, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_b73398e0b9a0484a9dae4f996d3def31_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            let v21 = v0[v20]
                if !isequal(v21,false)
                    for v22 = 1:v13
                        v10[v22] += Finch.and(Finch.and(v21,v1[v22,v20]),v2[v22])
                    end
                end
            end
        end
        return v0,v3,v4,v1,v5,v6,v10,v7,v8,v2,v9
    end
end)

function kernel_b73398e0b9a0484a9dae4f996d3def31(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_b73398e0b9a0484a9dae4f996d3def31_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 28
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#28601, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_0ef5ee79d49247519ded0cdbe252d4ac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            let v21 = v0[v20]
                if !isequal(v21,false)
                    for v22 = 1:v13
                        v10[v22] += Finch.and(Finch.and(v21,v1[v22,v20]),v2[v22])
                    end
                end
            end
        end
        return v3,v4,v5,v1,v6,v7,v10,v0,v8,v2,v9
    end
end)

function kernel_0ef5ee79d49247519ded0cdbe252d4ac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_0ef5ee79d49247519ded0cdbe252d4ac_scalars(v0, v1, v2, v3, v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 29
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#28574 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#28585 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: #frontier_alt#28601, #remaining_alt#28587, #remaining_in_dense#28589, #semiring_operand#28585, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_1e449113b9824e75966855759971d07d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= 0
        for v24 = 1:v13
            v11[v24] <<Finch.initwrite(0)>>= ifelse(v0[v24],(v1[v24] - v2[v24]),0)
        end
        for v25 = 1:v13
            v12[v25] := (v11[v25] <= v3[])
        end
        return v4,v5,v6,v12,v7,v8,v11,v9,v3,v0,v10
    end
end)

function kernel_1e449113b9824e75966855759971d07d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_1e449113b9824e75966855759971d07d_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 30
# arguments: #semiring_operand#28585 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #remaining_stored#28606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#28607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#28605 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_use_dense#28605, #remaining_alt#28587, #remaining_in_dense#28589, #semiring_operand#28585, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fb104b66559940b1a2f8a5450614116c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(max(min(finch_size(v0,0),v1[]),1),finch_size(v2,0))
        v13[] := (v12[] > (0.04 * finch_size(v2,0)))
        return v2,v13,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_fb104b66559940b1a2f8a5450614116c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_fb104b66559940b1a2f8a5450614116c_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 31
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#28585 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#28601_nnz_count#28604 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, k, remaining, remaining_count, ##frontier_alt#28601_nnz_count#28604
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_e02ce20e15584d73918a000606a6f56b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        v11 .= 0
        for v21 = 1:v12
            let v22 = v1[v21]
                let v23 = v0[v21]
                    v10[v21] <<Finch.initwrite(false)>>= Finch.and(v23,v22)
                    v11[] += !isequal(Finch.and(v23,v22),false)
                end
            end
        end
        return v10,v2,v3,v4,v5,v6,v7,v8,v0,v9,v11
    end
end)

function kernel_e02ce20e15584d73918a000606a6f56b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_e02ce20e15584d73918a000606a6f56b_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 32
# arguments: ##frontier_alt#28601_stored#28608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#28605 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#28609 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_to_sparse#28609, #frontier_use_dense#28605, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f5de569dae1948b9b40c474646456f1b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * finch_size(v1,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v1,v12,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_f5de569dae1948b9b40c474646456f1b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_f5de569dae1948b9b40c474646456f1b_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 33
# arguments: #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#28605 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28601, #frontier_use_dense#28605, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_250a9cf93bf34686b52d40b170c6a6d0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            let v20 = v0[v19]
                if !isequal(v20,false)
                    v10[v19] <<Finch.initwrite(false)>>= v20
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

function kernel_250a9cf93bf34686b52d40b170c6a6d0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_250a9cf93bf34686b52d40b170c6a6d0_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 34
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#28585 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#28605 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28601, #frontier_use_dense#28605, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_691dbf4c56f4452d8938ff229560d684_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            let v22 = v1[v21]
                let v23 = v0[v21]
                    if !isequal(Finch.and(v23,v22),false)
                        v11[v21] <<Finch.initwrite(false)>>= Finch.and(v23,v22)
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v11,v9,v0,v10
    end
end)

function kernel_691dbf4c56f4452d8938ff229560d684(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_691dbf4c56f4452d8938ff229560d684_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 35
# arguments: #frontier_use_dense#28605 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7134c2e772664cc28f772d460ef6d7d8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_7134c2e772664cc28f772d460ef6d7d8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_7134c2e772664cc28f772d460ef6d7d8_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 36
# arguments: #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#28601, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_476645167fa444caaa5a62aa9776ea7d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            let v21 = v0[v20]
                if !isequal(v21,false)
                    for v22 = 1:v13
                        v10[v22] += Finch.and(Finch.and(v21,v1[v22,v20]),v2[Finch.follow(v22)])
                    end
                end
            end
        end
        return v0,v2,v3,v1,v4,v5,v10,v6,v7,v8,v9
    end
end)

function kernel_476645167fa444caaa5a62aa9776ea7d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_476645167fa444caaa5a62aa9776ea7d_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 37
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#28601, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_3c45e2411ee4442eac8b43745b41f29c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            let v21 = v0[v20]
                if !isequal(v21,false)
                    for v22 = 1:v13
                        v10[v22] += Finch.and(Finch.and(v21,v1[v22,v20]),v2[Finch.follow(v22)])
                    end
                end
            end
        end
        return v3,v2,v4,v1,v5,v6,v10,v0,v7,v8,v9
    end
end)

function kernel_3c45e2411ee4442eac8b43745b41f29c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_3c45e2411ee4442eac8b43745b41f29c_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 38
# arguments: #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#28574 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#28585 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: #frontier_alt#28601, #remaining_alt#28587, #remaining_in_dense#28589, #semiring_operand#28585, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_4bedaada7319470cb80c9c9ac9bba5d5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= 0
        for v24 = 1:v13
            v11[v24] <<Finch.initwrite(0)>>= ifelse(v0[v24],(v1[v24] - v2[v24]),0)
        end
        for v25 = 1:v13
            v12[v25] := (v11[v25] <= v3[])
        end
        return v4,v0,v5,v12,v6,v7,v11,v8,v3,v9,v10
    end
end)

function kernel_4bedaada7319470cb80c9c9ac9bba5d5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_4bedaada7319470cb80c9c9ac9bba5d5_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 39
# arguments: #semiring_operand#28585 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##remaining_alt#28587_stored#28611 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#28612 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#28610 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_use_dense#28610, #remaining_alt#28587, #remaining_in_dense#28589, #semiring_operand#28585, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_fb104b66559940b1a2f8a5450614116c

# block kernel 40
# arguments: #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#28585 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#28601_nnz_count#28604 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, k, remaining, remaining_count, ##frontier_alt#28601_nnz_count#28604
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_d8fa54385bea407cbdb9ba87bc6c13e4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        v11 .= 0
        for v21 = 1:v12
            let v22 = v1[v21]
                let v23 = v0[v21]
                    v10[v21] <<Finch.initwrite(false)>>= Finch.and(v23,v22)
                    v11[] += !isequal(Finch.and(v23,v22),false)
                end
            end
        end
        return v10,v0,v2,v3,v4,v5,v6,v7,v8,v9,v11
    end
end)

function kernel_d8fa54385bea407cbdb9ba87bc6c13e4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_d8fa54385bea407cbdb9ba87bc6c13e4_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 41
# arguments: ##frontier_alt#28601_stored#28613 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#28610 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#28614 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_to_sparse#28614, #frontier_use_dense#28610, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_f5de569dae1948b9b40c474646456f1b

# block kernel 42
# arguments: #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#28610 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28601, #frontier_use_dense#28610, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_250a9cf93bf34686b52d40b170c6a6d0

# block kernel 43
# arguments: #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#28585 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#28610 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28601, #frontier_use_dense#28610, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_827d5d60a0aa433ebc6315de5077fa29_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            let v22 = v1[v21]
                let v23 = v0[v21]
                    if !isequal(Finch.and(v23,v22),false)
                        v11[v21] <<Finch.initwrite(false)>>= Finch.and(v23,v22)
                    end
                end
            end
        end
        return v2,v3,v0,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

function kernel_827d5d60a0aa433ebc6315de5077fa29(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_827d5d60a0aa433ebc6315de5077fa29_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 44
# arguments: #frontier_use_dense#28610 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_7134c2e772664cc28f772d460ef6d7d8

# block kernel 45
# arguments: #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_06db4a4701504d0f936387e808c9cb6d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

function kernel_06db4a4701504d0f936387e808c9cb6d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_06db4a4701504d0f936387e808c9cb6d_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_62533854459a41cdad410b4fd49ff393_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v11,v8,v9,v10
    end
end)

function kernel_62533854459a41cdad410b4fd49ff393(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_62533854459a41cdad410b4fd49ff393_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 47
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28582 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#28582, #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_in_dense#28589, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a7801c0544a5421bbbd3545749827f20_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v12,v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11
    end
end)

function kernel_a7801c0544a5421bbbd3545749827f20(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_a7801c0544a5421bbbd3545749827f20_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 48
# arguments: #remaining_in_dense#28589 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#28600 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, #remaining_in_alt#28600, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ed407451bd3546a0ab5acb0906960fa5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_ed407451bd3546a0ab5acb0906960fa5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_ed407451bd3546a0ab5acb0906960fa5_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 49
# arguments: #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28603 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#28590 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28601, #frontier_in_dense#28603, #remaining_alt#28587, G, decomp, degree, k, remaining, remaining_count, #remaining_nnz_count#28590
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
    Finch.@finch_kernel function kernel_6b5b25e3fda74f0a87ee49f3c805d49e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= false
        v9 .= 0
        for v17 = 1:v10
            let v18 = v0[v17]
                v8[v17] <<Finch.initwrite(false)>>= v18
                v9[] += !isequal(v18,false)
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v8,v7,v9
    end
end)

function kernel_6b5b25e3fda74f0a87ee49f3c805d49e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_6b5b25e3fda74f0a87ee49f3c805d49e_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 50
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28587 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#28581 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#28581, #frontier_alt#28601, #remaining_alt#28587, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6ecb3358879c4adfac7aa0c0961f1be9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v8,v1,v2,v3,v4,v5,v6,v7,v0
    end
end)

function kernel_6ecb3358879c4adfac7aa0c0961f1be9(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_6ecb3358879c4adfac7aa0c0961f1be9_scalars(glam_s_v0, v1, v2, v3, v4, v5, glam_s_v6, v7, glam_s_v8)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Vector{Int64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function kcore_all(G)
    local _init_arg_28577, frontier, _init_arg_28579, decomp, degree, remaining, remaining_count, k, _condition_28581, _init_arg_28588, _remaining_nnz_count_28590, _remaining_alt_28587, _init_arg_28602, _frontier_alt_28601, __frontier_alt_28601_nnz_count_28604, frontier_count, _condition_28582, _remaining_in_dense_28589, _frontier_in_dense_28603, _remaining_count_28573, _remaining_stored_28592, _remaining_est_28593, _remaining_use_dense_28591, _remaining_nnz_delta_28854, _remaining_stored_28594, _remaining_to_sparse_28595, __remaining_alt_28587_stored_28596, _remaining_est_28597, _remaining_stored_28598, _remaining_to_sparse_28599, _frontier_stored_28615, _remaining_nnz_delta_29182, delta, _degree_28574, _semiring_operand_28585, _remaining_stored_28606, _frontier_est_28607, _frontier_use_dense_28605, __frontier_alt_28601_stored_28608, _frontier_to_sparse_28609, __remaining_alt_28587_stored_28611, _frontier_est_28612, _frontier_use_dense_28610, __frontier_alt_28601_stored_28613, _frontier_to_sparse_28614, _remaining_in_alt_28600
    glam_args = (G, )
    _init_arg_28577 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_28577, G, ) = kernel_bb3c0ff7d9a04980bc6b072f4e84e762(G, _init_arg_28577)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_28577[]))), Int(_init_arg_28577[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_28577[])), Finch.PlusOneVector(Int64[])))
    _init_arg_28577 = glam_release!(_init_arg_28577, glam_args)
    _init_arg_28579 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_28579, G, frontier, ) = kernel_b7f5d2b0f0f4439f9cc5b2e3cd3bb266(G, frontier, _init_arg_28579)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_28579[]))), Int(_init_arg_28579[])))
    _init_arg_28579 = glam_release!(_init_arg_28579, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_28581 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    _init_arg_28588 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _remaining_nnz_count_28590 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_condition_28581, _init_arg_28588, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_28590, ) = kernel_fc2dde8a4d32417b806b1ab95b73fe90(G, decomp, frontier, degree, remaining, remaining_count, k, _condition_28581, _init_arg_28588, _remaining_nnz_count_28590, finch_size(G, 0), finch_size(G, 1))
    _remaining_alt_28587 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_28588[]))), Int(_init_arg_28588[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_28588[])), Finch.PlusOneVector(Int64[])))
    _init_arg_28588 = glam_release!(_init_arg_28588, glam_args)
    _init_arg_28602 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_condition_28581, _init_arg_28602, _remaining_alt_28587, G, decomp, degree, k, remaining, remaining_count, ) = kernel_7786baab5b424d359264bd5fc8fcc454(frontier, _condition_28581, _remaining_alt_28587, G, decomp, degree, k, remaining, remaining_count, _init_arg_28602)
    frontier = glam_release!(frontier, glam_args)
    _frontier_alt_28601 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_28602[]))), Int(_init_arg_28602[])))
    _init_arg_28602 = glam_release!(_init_arg_28602, glam_args)
    __frontier_alt_28601_nnz_count_28604 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_alt_28601_nnz_count_28604 = glam_release!(__frontier_alt_28601_nnz_count_28604, glam_args)
    while _condition_28581[]
        _condition_28581 = glam_release!(_condition_28581, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_28582 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _remaining_in_dense_28589 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _frontier_in_dense_28603 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_28582, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_ff2cda8b91974a1cbcc32f33f8e1b3be(k, degree, remaining, decomp, _frontier_alt_28601, _remaining_alt_28587, G, remaining_count, frontier, frontier_count, _condition_28582, _remaining_in_dense_28589, _frontier_in_dense_28603, finch_size(degree, 0), finch_size(remaining, 0))
        while _condition_28582[]
            _condition_28582 = glam_release!(_condition_28582, glam_args)
            _remaining_count_28573 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9ca42dfcd7b24227a3ef2c41bfd45498(remaining_count, frontier_count, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, _remaining_count_28573)
            frontier_count = glam_release!(frontier_count, glam_args)
            if _frontier_in_dense_28603[]
                if _remaining_in_dense_28589[]
                    _remaining_in_dense_28589 = glam_release!(_remaining_in_dense_28589, glam_args)
                    _remaining_stored_28592 = glam_nnz(remaining, _remaining_nnz_count_28590, 0)
                    _remaining_est_28593 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_28591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_303d246e02044ce686bcf053412398ce(_remaining_stored_28592, _frontier_alt_28601, remaining, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining_count, _remaining_est_28593, _remaining_use_dense_28591)
                    _remaining_est_28593 = glam_release!(_remaining_est_28593, glam_args)
                    _remaining_stored_28592 = glam_release!(_remaining_stored_28592, glam_args)
                    if _remaining_use_dense_28591[]
                        _remaining_nnz_delta_28854 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_28590, ) = kernel_c302b78b4a6648a49576f6c1f2ae9d2e(remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_count_28590, _remaining_nnz_delta_28854, finch_size(remaining, 0))
                        _remaining_nnz_delta_28854 = glam_release!(_remaining_nnz_delta_28854, glam_args)
                        _remaining_use_dense_28591 = glam_release!(_remaining_use_dense_28591, glam_args)
                        _remaining_stored_28594 = glam_nnz(remaining, _remaining_nnz_count_28590, 0)
                        _remaining_use_dense_28591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_28595 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_to_sparse_28595, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_04bd497efc0d427d970cefa053b4a318(_remaining_stored_28594, remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_28591, _remaining_to_sparse_28595)
                        _remaining_stored_28594 = glam_release!(_remaining_stored_28594, glam_args)
                        if _remaining_to_sparse_28595[]
                            _remaining_to_sparse_28595 = glam_release!(_remaining_to_sparse_28595, glam_args)
                            _remaining_alt_28587 = glam_release!(_remaining_alt_28587, glam_args)
                            _remaining_alt_28587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8eaed2360ae64e34ae095aec8eb41cea(remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_28587, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_28595 = glam_release!(_remaining_to_sparse_28595, glam_args)
                        end
                    else
                        _remaining_alt_28587 = glam_release!(_remaining_alt_28587, glam_args)
                        _remaining_alt_28587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b746163757be4f80b0e810a03e478c68(remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_28587, finch_size(remaining, 0))
                    end
                else
                    _remaining_in_dense_28589 = glam_release!(_remaining_in_dense_28589, glam_args)
                    __remaining_alt_28587_stored_28596 = glam_dimension_size(_remaining_alt_28587, 0)
                    _remaining_est_28597 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_28591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_303d246e02044ce686bcf053412398ce(__remaining_alt_28587_stored_28596, _frontier_alt_28601, remaining, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining_count, _remaining_est_28597, _remaining_use_dense_28591)
                    __remaining_alt_28587_stored_28596 = glam_release!(__remaining_alt_28587_stored_28596, glam_args)
                    _remaining_est_28597 = glam_release!(_remaining_est_28597, glam_args)
                    if _remaining_use_dense_28591[]
                        _remaining_nnz_count_28590 = glam_release!(_remaining_nnz_count_28590, glam_args)
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_28587, 0), ))
                        _remaining_nnz_count_28590 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_28590, ) = kernel_cb25656683484006a3441d5ef7f226ee(_remaining_alt_28587, _frontier_alt_28601, _frontier_in_dense_28603, G, decomp, degree, frontier, k, remaining_count, remaining, _remaining_nnz_count_28590, finch_size(_remaining_alt_28587, 0))
                        _remaining_use_dense_28591 = glam_release!(_remaining_use_dense_28591, glam_args)
                        _remaining_stored_28598 = glam_nnz(remaining, _remaining_nnz_count_28590, 0)
                        _remaining_use_dense_28591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_28599 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_to_sparse_28599, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_04bd497efc0d427d970cefa053b4a318(_remaining_stored_28598, remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_28591, _remaining_to_sparse_28599)
                        _remaining_stored_28598 = glam_release!(_remaining_stored_28598, glam_args)
                        if _remaining_to_sparse_28599[]
                            _remaining_to_sparse_28599 = glam_release!(_remaining_to_sparse_28599, glam_args)
                            _remaining_alt_28587 = glam_release!(_remaining_alt_28587, glam_args)
                            _remaining_alt_28587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8eaed2360ae64e34ae095aec8eb41cea(remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_28587, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_28599 = glam_release!(_remaining_to_sparse_28599, glam_args)
                        end
                    else
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_887e7c7c9669463cb4b81081616d73eb(_remaining_alt_28587, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_remaining_alt_28587, 0))
                    end
                end
            else
                _frontier_stored_28615 = glam_dimension_size(frontier, 0)
                if _remaining_in_dense_28589[]
                    _remaining_in_dense_28589 = glam_release!(_remaining_in_dense_28589, glam_args)
                    _remaining_stored_28592 = glam_nnz(remaining, _remaining_nnz_count_28590, 0)
                    _remaining_est_28593 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_28591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0d5272232e4b492c9f6de2487c048988(_remaining_stored_28592, frontier, _frontier_stored_28615, remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, k, remaining_count, _remaining_est_28593, _remaining_use_dense_28591)
                    _frontier_stored_28615 = glam_release!(_frontier_stored_28615, glam_args)
                    _remaining_est_28593 = glam_release!(_remaining_est_28593, glam_args)
                    _remaining_stored_28592 = glam_release!(_remaining_stored_28592, glam_args)
                    if _remaining_use_dense_28591[]
                        _remaining_nnz_delta_29182 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_28590, ) = kernel_35a218987a4c420ba89f80028fc443d6(remaining, frontier, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, k, remaining_count, _remaining_nnz_count_28590, _remaining_nnz_delta_29182, finch_size(remaining, 0))
                        _remaining_nnz_delta_29182 = glam_release!(_remaining_nnz_delta_29182, glam_args)
                        _remaining_use_dense_28591 = glam_release!(_remaining_use_dense_28591, glam_args)
                        _remaining_stored_28594 = glam_nnz(remaining, _remaining_nnz_count_28590, 0)
                        _remaining_use_dense_28591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_28595 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_to_sparse_28595, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_04bd497efc0d427d970cefa053b4a318(_remaining_stored_28594, remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_28591, _remaining_to_sparse_28595)
                        _remaining_stored_28594 = glam_release!(_remaining_stored_28594, glam_args)
                        if _remaining_to_sparse_28595[]
                            _remaining_to_sparse_28595 = glam_release!(_remaining_to_sparse_28595, glam_args)
                            _remaining_alt_28587 = glam_release!(_remaining_alt_28587, glam_args)
                            _remaining_alt_28587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8eaed2360ae64e34ae095aec8eb41cea(remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_28587, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_28595 = glam_release!(_remaining_to_sparse_28595, glam_args)
                        end
                    else
                        _remaining_alt_28587 = glam_release!(_remaining_alt_28587, glam_args)
                        _remaining_alt_28587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_466e52aa751c431a83d9f2f2b879d559(remaining, frontier, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_use_dense_28591, G, decomp, degree, k, remaining_count, _remaining_alt_28587, finch_size(remaining, 0))
                    end
                else
                    _remaining_in_dense_28589 = glam_release!(_remaining_in_dense_28589, glam_args)
                    __remaining_alt_28587_stored_28596 = glam_dimension_size(_remaining_alt_28587, 0)
                    _remaining_est_28597 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_28591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0d5272232e4b492c9f6de2487c048988(__remaining_alt_28587_stored_28596, frontier, _frontier_stored_28615, remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, k, remaining_count, _remaining_est_28597, _remaining_use_dense_28591)
                    __remaining_alt_28587_stored_28596 = glam_release!(__remaining_alt_28587_stored_28596, glam_args)
                    _frontier_stored_28615 = glam_release!(_frontier_stored_28615, glam_args)
                    _remaining_est_28597 = glam_release!(_remaining_est_28597, glam_args)
                    if _remaining_use_dense_28591[]
                        _remaining_nnz_count_28590 = glam_release!(_remaining_nnz_count_28590, glam_args)
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_28587, 0), ))
                        _remaining_nnz_count_28590 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_28590, ) = kernel_1e74dfd33fd0490f8fd34afe9d5f6bbf(_remaining_alt_28587, frontier, _frontier_alt_28601, _frontier_in_dense_28603, G, decomp, degree, k, remaining_count, remaining, _remaining_nnz_count_28590, finch_size(_remaining_alt_28587, 0))
                        _remaining_use_dense_28591 = glam_release!(_remaining_use_dense_28591, glam_args)
                        _remaining_stored_28598 = glam_nnz(remaining, _remaining_nnz_count_28590, 0)
                        _remaining_use_dense_28591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_28599 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_to_sparse_28599, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_04bd497efc0d427d970cefa053b4a318(_remaining_stored_28598, remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_28591, _remaining_to_sparse_28599)
                        _remaining_stored_28598 = glam_release!(_remaining_stored_28598, glam_args)
                        if _remaining_to_sparse_28599[]
                            _remaining_to_sparse_28599 = glam_release!(_remaining_to_sparse_28599, glam_args)
                            _remaining_alt_28587 = glam_release!(_remaining_alt_28587, glam_args)
                            _remaining_alt_28587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8eaed2360ae64e34ae095aec8eb41cea(remaining, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_28587, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_28599 = glam_release!(_remaining_to_sparse_28599, glam_args)
                        end
                    else
                        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0a91ba7df5e84baeb0471c845e38890f(_remaining_alt_28587, frontier, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_use_dense_28591, G, decomp, degree, k, remaining, remaining_count, finch_size(_remaining_alt_28587, 0))
                    end
                end
            end
            _remaining_in_dense_28589 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, _remaining_use_dense_28591, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a3da6d788d2547b88fff50460ccc7abb(_remaining_use_dense_28591, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_28589)
            if _remaining_use_dense_28591[]
                _remaining_use_dense_28591 = glam_release!(_remaining_use_dense_28591, glam_args)
                if _frontier_in_dense_28603[]
                    _frontier_in_dense_28603 = glam_release!(_frontier_in_dense_28603, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_b73398e0b9a0484a9dae4f996d3def31(_frontier_alt_28601, G, remaining, _remaining_alt_28587, _remaining_in_dense_28589, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_28601, 0), finch_size(G, 1))
                else
                    _frontier_in_dense_28603 = glam_release!(_frontier_in_dense_28603, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_0ef5ee79d49247519ded0cdbe252d4ac(frontier, G, remaining, _frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                end
                _degree_28574 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                _semiring_operand_28585 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(remaining, 0), ))
                glam_release!(degree, glam_args)
                (_frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, _semiring_operand_28585, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1e449113b9824e75966855759971d07d(remaining, degree, delta, k, _frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, frontier, remaining_count, _degree_28574, _semiring_operand_28585, finch_size(remaining, 0))
                delta = glam_release!(delta, glam_args)
                _remaining_stored_28606 = glam_nnz(remaining, _remaining_nnz_count_28590, 0)
                _frontier_est_28607 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _frontier_use_dense_28605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_28601, _frontier_use_dense_28605, _remaining_alt_28587, _remaining_in_dense_28589, _semiring_operand_28585, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fb104b66559940b1a2f8a5450614116c(_semiring_operand_28585, _remaining_stored_28606, _frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_28607, _frontier_use_dense_28605)
                _frontier_est_28607 = glam_release!(_frontier_est_28607, glam_args)
                _remaining_stored_28606 = glam_release!(_remaining_stored_28606, glam_args)
                if _frontier_use_dense_28605[]
                    _frontier_alt_28601 = glam_release!(_frontier_alt_28601, glam_args)
                    _frontier_alt_28601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                    __frontier_alt_28601_nnz_count_28604 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, __frontier_alt_28601_nnz_count_28604, ) = kernel_e02ce20e15584d73918a000606a6f56b(remaining, _semiring_operand_28585, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining_count, _frontier_alt_28601, __frontier_alt_28601_nnz_count_28604, finch_size(remaining, 0))
                    _frontier_use_dense_28605 = glam_release!(_frontier_use_dense_28605, glam_args)
                    _semiring_operand_28585 = glam_release!(_semiring_operand_28585, glam_args)
                    __frontier_alt_28601_stored_28608 = glam_nnz(_frontier_alt_28601, __frontier_alt_28601_nnz_count_28604, 0)
                    __frontier_alt_28601_nnz_count_28604 = glam_release!(__frontier_alt_28601_nnz_count_28604, glam_args)
                    _frontier_use_dense_28605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _frontier_to_sparse_28609 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28601, _frontier_to_sparse_28609, _frontier_use_dense_28605, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f5de569dae1948b9b40c474646456f1b(__frontier_alt_28601_stored_28608, _frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_use_dense_28605, _frontier_to_sparse_28609)
                    __frontier_alt_28601_stored_28608 = glam_release!(__frontier_alt_28601_stored_28608, glam_args)
                    if _frontier_to_sparse_28609[]
                        _frontier_to_sparse_28609 = glam_release!(_frontier_to_sparse_28609, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_28601, 0), ))
                        (_frontier_alt_28601, _frontier_use_dense_28605, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_250a9cf93bf34686b52d40b170c6a6d0(_frontier_alt_28601, _frontier_use_dense_28605, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_28601, 0))
                    else
                        _frontier_to_sparse_28609 = glam_release!(_frontier_to_sparse_28609, glam_args)
                    end
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                    (_frontier_alt_28601, _frontier_use_dense_28605, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_691dbf4c56f4452d8938ff229560d684(remaining, _semiring_operand_28585, _frontier_alt_28601, _frontier_use_dense_28605, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, k, remaining_count, frontier, finch_size(remaining, 0))
                    _semiring_operand_28585 = glam_release!(_semiring_operand_28585, glam_args)
                end
                _frontier_in_dense_28603 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7134c2e772664cc28f772d460ef6d7d8(_frontier_use_dense_28605, _frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_28603)
                _frontier_use_dense_28605 = glam_release!(_frontier_use_dense_28605, glam_args)
            else
                _remaining_use_dense_28591 = glam_release!(_remaining_use_dense_28591, glam_args)
                if _frontier_in_dense_28603[]
                    _frontier_in_dense_28603 = glam_release!(_frontier_in_dense_28603, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_476645167fa444caaa5a62aa9776ea7d(_frontier_alt_28601, G, _remaining_alt_28587, _remaining_in_dense_28589, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_28601, 0), finch_size(G, 1))
                else
                    _frontier_in_dense_28603 = glam_release!(_frontier_in_dense_28603, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_3c45e2411ee4442eac8b43745b41f29c(frontier, G, _remaining_alt_28587, _frontier_alt_28601, _remaining_in_dense_28589, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                end
                _degree_28574 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_28587, 0), ))
                _semiring_operand_28585 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_remaining_alt_28587, 0), ))
                glam_release!(degree, glam_args)
                (_frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, _semiring_operand_28585, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4bedaada7319470cb80c9c9ac9bba5d5(_remaining_alt_28587, degree, delta, k, _frontier_alt_28601, _remaining_in_dense_28589, G, decomp, frontier, remaining, remaining_count, _degree_28574, _semiring_operand_28585, finch_size(_remaining_alt_28587, 0))
                delta = glam_release!(delta, glam_args)
                __remaining_alt_28587_stored_28611 = glam_dimension_size(_remaining_alt_28587, 0)
                _frontier_est_28612 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _frontier_use_dense_28610 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_28601, _frontier_use_dense_28610, _remaining_alt_28587, _remaining_in_dense_28589, _semiring_operand_28585, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fb104b66559940b1a2f8a5450614116c(_semiring_operand_28585, __remaining_alt_28587_stored_28611, _frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_28612, _frontier_use_dense_28610)
                __remaining_alt_28587_stored_28611 = glam_release!(__remaining_alt_28587_stored_28611, glam_args)
                _frontier_est_28612 = glam_release!(_frontier_est_28612, glam_args)
                if _frontier_use_dense_28610[]
                    _frontier_alt_28601 = glam_release!(_frontier_alt_28601, glam_args)
                    _frontier_alt_28601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_28587, 0), ))
                    __frontier_alt_28601_nnz_count_28604 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, __frontier_alt_28601_nnz_count_28604, ) = kernel_d8fa54385bea407cbdb9ba87bc6c13e4(_remaining_alt_28587, _semiring_operand_28585, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_alt_28601, __frontier_alt_28601_nnz_count_28604, finch_size(_remaining_alt_28587, 0))
                    _frontier_use_dense_28610 = glam_release!(_frontier_use_dense_28610, glam_args)
                    _semiring_operand_28585 = glam_release!(_semiring_operand_28585, glam_args)
                    __frontier_alt_28601_stored_28613 = glam_nnz(_frontier_alt_28601, __frontier_alt_28601_nnz_count_28604, 0)
                    __frontier_alt_28601_nnz_count_28604 = glam_release!(__frontier_alt_28601_nnz_count_28604, glam_args)
                    _frontier_use_dense_28610 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _frontier_to_sparse_28614 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28601, _frontier_to_sparse_28614, _frontier_use_dense_28610, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f5de569dae1948b9b40c474646456f1b(__frontier_alt_28601_stored_28613, _frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_use_dense_28610, _frontier_to_sparse_28614)
                    __frontier_alt_28601_stored_28613 = glam_release!(__frontier_alt_28601_stored_28613, glam_args)
                    if _frontier_to_sparse_28614[]
                        _frontier_to_sparse_28614 = glam_release!(_frontier_to_sparse_28614, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_28601, 0), ))
                        (_frontier_alt_28601, _frontier_use_dense_28610, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_250a9cf93bf34686b52d40b170c6a6d0(_frontier_alt_28601, _frontier_use_dense_28610, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_28601, 0))
                    else
                        _frontier_to_sparse_28614 = glam_release!(_frontier_to_sparse_28614, glam_args)
                    end
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_28587, 0), ))
                    (_frontier_alt_28601, _frontier_use_dense_28610, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_827d5d60a0aa433ebc6315de5077fa29(_remaining_alt_28587, _semiring_operand_28585, _frontier_alt_28601, _frontier_use_dense_28610, _remaining_in_dense_28589, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_remaining_alt_28587, 0))
                    _semiring_operand_28585 = glam_release!(_semiring_operand_28585, glam_args)
                end
                _frontier_in_dense_28603 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7134c2e772664cc28f772d460ef6d7d8(_frontier_use_dense_28610, _frontier_alt_28601, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_28603)
                _frontier_use_dense_28610 = glam_release!(_frontier_use_dense_28610, glam_args)
            end
            if _frontier_in_dense_28603[]
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_06db4a4701504d0f936387e808c9cb6d(_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_28601, 0))
            else
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_62533854459a41cdad410b4fd49ff393(frontier, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
            end
            _condition_28582 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (_condition_28582, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_a7801c0544a5421bbbd3545749827f20(frontier_count, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_dense_28589, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_28582)
        end
        _condition_28582 = glam_release!(_condition_28582, glam_args)
        _remaining_in_alt_28600 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, _remaining_in_alt_28600, G, decomp, degree, k, remaining, remaining_count, ) = kernel_ed407451bd3546a0ab5acb0906960fa5(_remaining_in_dense_28589, _frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_28600)
        _remaining_in_dense_28589 = glam_release!(_remaining_in_dense_28589, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_28600[]
            _remaining_in_alt_28600 = glam_release!(_remaining_in_alt_28600, glam_args)
            _remaining_nnz_count_28590 = glam_release!(_remaining_nnz_count_28590, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_28587, 0), ))
            _remaining_nnz_count_28590 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_frontier_alt_28601, _frontier_in_dense_28603, _remaining_alt_28587, G, decomp, degree, k, remaining, remaining_count, _remaining_nnz_count_28590, ) = kernel_6b5b25e3fda74f0a87ee49f3c805d49e(_remaining_alt_28587, _frontier_alt_28601, _frontier_in_dense_28603, G, decomp, degree, k, remaining_count, remaining, _remaining_nnz_count_28590, finch_size(_remaining_alt_28587, 0))
        else
            _remaining_in_alt_28600 = glam_release!(_remaining_in_alt_28600, glam_args)
        end
        if _frontier_in_dense_28603[]
            _frontier_in_dense_28603 = glam_release!(_frontier_in_dense_28603, glam_args)
        else
            _frontier_in_dense_28603 = glam_release!(_frontier_in_dense_28603, glam_args)
        end
        _condition_28581 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_28581, _frontier_alt_28601, _remaining_alt_28587, G, decomp, degree, k, remaining, remaining_count, ) = kernel_6ecb3358879c4adfac7aa0c0961f1be9(remaining_count, _frontier_alt_28601, _remaining_alt_28587, G, decomp, degree, k, remaining, _condition_28581)
    end
    _condition_28581 = glam_release!(_condition_28581, glam_args)
    return (decomp, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = kcore_all(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
